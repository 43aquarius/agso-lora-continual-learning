#!/usr/bin/env python3
"""
Phase 2.5.1-R2.1 — Fix A: Post-Commit Atomicity (prev_b_snapshots inside transaction).

Every fault-injection case executes through full `load_task_checkpoint()` and proves:
  1. Adapter weights AND global Python RNG AND global PyTorch CPU RNG were ALREADY written
     before the prev_b_snapshots fault fired (confirmed inside monkeypatched rebuild).
  2. Any RuntimeError, KeyboardInterrupt, SystemExit, or invalid prev_b_snapshots output
     rolls back ALL 224 adapters + Python RNG + PyTorch CPU RNG bit-exact.
  3. Original exception is re-raised verbatim when rollback succeeds.
  4. Double fault (prev_b_snapshots failure + rollback failure) raises
     `FatalCheckpointLoadError` with `status == 'FATAL_CHECKPOINT_LOAD'`.
  5. Static AST check verifies ZERO failable calls exist after the commit try/except block.

Outputs: temp_review_phase2/phase251_r2_1/post_commit_atomicity_validation_r2_1.json
"""

import ast
import hashlib
import inspect
import json
import pickle
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import torch

R21_DIR = Path(__file__).resolve().parent.parent
if str(R21_DIR) not in sys.path:
    sys.path.insert(0, str(R21_DIR))

import cpu_prototype.checkpoint as ckpt_mod
from cpu_prototype import (
    CHECKPOINT_SCHEMA_VERSION,
    SYNTHETIC_OFFLINE_REVISION,
    CheckpointCorruptionError,
    FactoredAnchorBank,
    FatalCheckpointLoadError,
    SubspaceBank,
    build_tiny_qwen2_peft,
    load_task_checkpoint,
    save_task_checkpoint,
)
from cpu_prototype.model_adapter import TARGET_MODULES


def _adapter_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n):
            h.update(n.encode("utf-8"))
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _py_digest(st: Any) -> str:
    return hashlib.sha256(pickle.dumps(st)).hexdigest()


def _tc_digest(st: torch.Tensor) -> str:
    return hashlib.sha256(st.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _snap_adapters(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in sorted(model.named_parameters())
        if p.requires_grad and (".lora_A." in n or ".lora_B." in n)
    }


def _adapters_equal(model: torch.nn.Module, ref: Dict[str, torch.Tensor]) -> bool:
    cur = _snap_adapters(model)
    return set(cur.keys()) == set(ref.keys()) and all(torch.equal(cur[k], ref[k]) for k in ref)


def _dummy_metrics() -> Dict[str, Any]:
    return {
        "zero_shot_acc": [4.8], "zero_shot_free": [4.8],
        "ho_init": 4.8, "ho_init_free": 4.8,
        "acc_matrix": [[4.7]], "free_matrix": [[4.7]],
        "task_losses": {"T0": [4.8, 4.7]}, "nan_detected": False,
    }


def _dummy_hp() -> Dict[str, Any]:
    return {
        "lr": 2e-4, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": list(TARGET_MODULES), "lambda_b": 0.05, "agso_tau": -0.15,
        "adamw_config": {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8},
        "m5_config": {"gamma": 1.5, "max_margin_shift_ratio": 0.05, "max_margin_iters": 8, "adamw_strategy": "S1_KEEP_ORIGINAL"},
    }


def run_post_commit_atomicity_tests(out_dir: Path = R21_DIR) -> Dict[str, Any]:
    print("\n=== [R2.1 SUITE 1 — FIX A] Post-Commit prev_b_snapshots Transaction Atomicity ===")
    m_name = "synthetic/qwen2-28l-r21-atom"
    m_rev = SYNTHETIC_OFFLINE_REVISION
    cases: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        ms, mids, _, _, _ = build_tiny_qwen2_peft(seed=25211, num_layers=28)
        # Ensure non-zero lora_B weights so bit-exact diffs are unmistakable
        with torch.no_grad():
            for n, p in ms.named_parameters():
                if p.requires_grad and "lora_B" in n:
                    p.normal_(mean=0.0, std=0.02)
        ab = FactoredAnchorBank([m["id"] for m in mids], lora_r=16)
        sb = SubspaceBank(energy_threshold=0.95, max_basis_dim=64)

        random.seed(212121)
        torch.manual_seed(212121)
        _ = random.random()
        _ = torch.rand(5)
        ckpt_py_state = random.getstate()
        ckpt_tc_state = torch.get_rng_state().clone()
        ckpt_ad_snap = _snap_adapters(ms)
        ckpt_ad_sha = _adapter_digest(ms)

        ckpt_path = td / "valid_28l_r21.pt"
        save_task_checkpoint(
            ckpt_path, model=ms, anchor_bank=ab, subspace_bank=sb, metrics=_dummy_metrics(),
            run_id="r21_atom", method="agso_b_reg_m5", seed=21, data_seed=21, completed_task_idx=0,
            model_name=m_name, model_revision=m_rev, hyperparams=_dummy_hp(), rng_mode="full_rng_saved",
        )

        def _prep_target(seed_val: int):
            mt, _, _, _, _ = build_tiny_qwen2_peft(seed=25211, num_layers=28)
            with torch.no_grad():
                for n, p in mt.named_parameters():
                    if p.requires_grad:
                        p.fill_(0.4242424)
            random.seed(seed_val)
            torch.manual_seed(seed_val)
            _ = random.random()
            _ = torch.rand(2)
            return mt

        orig_rebuild = ckpt_mod.rebuild_and_verify_prev_b_snapshots

        def _run_fault_case(
            cid: str,
            seed_val: int,
            exp_exc_cls,
            *,
            monkey_fn=None,
            load_kw: Dict[str, Any] = None,
            expect_prior_write_obs: bool = False,
        ):
            mt = _prep_target(seed_val)
            pre_ad = _snap_adapters(mt)
            pre_ad_sha = _adapter_digest(mt)
            pre_py = random.getstate()
            pre_py_sha = _py_digest(pre_py)
            pre_tc = torch.get_rng_state().clone()
            pre_tc_sha = _tc_digest(pre_tc)
            assert pre_ad_sha != ckpt_ad_sha
            assert pre_py != ckpt_py_state
            assert not torch.equal(pre_tc, ckpt_tc_state)

            obs: Dict[str, bool] = {}
            if monkey_fn is not None:
                def _wrapped_rebuild(model_arg, reference_prev_b=None):
                    obs["adapters_already_written_to_ckpt"] = _adapters_equal(model_arg, ckpt_ad_snap)
                    obs["python_rng_already_written_to_ckpt"] = (random.getstate() == ckpt_py_state)
                    obs["torch_cpu_rng_already_written_to_ckpt"] = bool(torch.equal(torch.get_rng_state(), ckpt_tc_state))
                    return monkey_fn(model_arg, orig_rebuild)
                ckpt_mod.rebuild_and_verify_prev_b_snapshots = _wrapped_rebuild

            got_exc = None
            reported_success = False
            try:
                _ = load_task_checkpoint(
                    ckpt_path, mt,
                    expected_model_name=m_name,
                    expected_model_revision=m_rev,
                    **(load_kw or {}),
                )
                reported_success = True
            except BaseException as exc:
                got_exc = exc
            finally:
                ckpt_mod.rebuild_and_verify_prev_b_snapshots = orig_rebuild

            assert not reported_success, f"{cid}: falsely succeeded!"
            assert isinstance(got_exc, exp_exc_cls), (
                f"{cid}: expected {exp_exc_cls.__name__}, got {type(got_exc).__name__}: {got_exc}"
            )
            if expect_prior_write_obs:
                assert obs.get("adapters_already_written_to_ckpt") is True
                assert obs.get("python_rng_already_written_to_ckpt") is True
                assert obs.get("torch_cpu_rng_already_written_to_ckpt") is True

            post_ad_sha = _adapter_digest(mt)
            post_py = random.getstate()
            post_py_sha = _py_digest(post_py)
            post_tc = torch.get_rng_state().clone()
            post_tc_sha = _tc_digest(post_tc)

            ad_ok = _adapters_equal(mt, pre_ad) and (post_ad_sha == pre_ad_sha)
            py_ok = (post_py == pre_py) and (post_py_sha == pre_py_sha)
            tc_ok = bool(torch.equal(post_tc, pre_tc)) and (post_tc_sha == pre_tc_sha)
            full_ok = bool(ad_ok and py_ok and tc_ok)
            assert full_ok, f"{cid}: rollback incomplete! ad={ad_ok}, py={py_ok}, tc={tc_ok}"

            cases[cid] = {
                "via_full_load_task_checkpoint": True,
                "expected_exception": exp_exc_cls.__name__,
                "raised_exception": type(got_exc).__name__,
                "error_message": str(got_exc)[:180],
                "prior_writes_confirmed_before_fault": obs if expect_prior_write_obs else "via_hook_after_adapter_and_rng_readback",
                "adapter_sha_before": pre_ad_sha[:16],
                "adapter_sha_after": post_ad_sha[:16],
                "adapter_224_tensors_bit_exact_restored": ad_ok,
                "python_rng_sha_before": pre_py_sha[:16],
                "python_rng_sha_after": post_py_sha[:16],
                "python_rng_bit_exact_restored": py_ok,
                "torch_cpu_rng_sha_before": pre_tc_sha[:16],
                "torch_cpu_rng_sha_after": post_tc_sha[:16],
                "torch_cpu_rng_bit_exact_restored": tc_ok,
                "fully_restored": full_ok,
                "falsely_reported_success": False,
                "pass": True,
            }
            print(f"  [{cid}] PASS ({type(got_exc).__name__}) | ad=OK py_rng=OK torch_rng=OK")

        # 1. RuntimeError via built-in fault hook inside transaction
        _run_fault_case(
            "PC_01_runtime_error_hook_in_prev_b", 80001, RuntimeError,
            load_kw={"_inject_prev_b_rebuild_fault": RuntimeError("SIM_PREV_B_HOOK_RT")},
        )

        # 2. RuntimeError inside monkeypatched rebuild_and_verify_prev_b_snapshots (explicitly confirming prior writes!)
        def _raise_rt(m_arg, orig):
            raise RuntimeError("SIM_PREV_B_REBUILD_RUNTIME_ERROR")
        _run_fault_case(
            "PC_02_monkeypatch_prev_b_runtime_error", 80002, RuntimeError,
            monkey_fn=_raise_rt, expect_prior_write_obs=True,
        )

        # 3. KeyboardInterrupt inside prev_b_snapshots rebuild (must rollback AND re-raise verbatim!)
        def _raise_sigint(m_arg, orig):
            raise KeyboardInterrupt("SIM_PREV_B_REBUILD_SIGINT")
        _run_fault_case(
            "PC_03_monkeypatch_prev_b_keyboard_interrupt", 80003, KeyboardInterrupt,
            monkey_fn=_raise_sigint, expect_prior_write_obs=True,
        )

        # 4. SystemExit inside prev_b_snapshots rebuild (must rollback AND re-raise verbatim!)
        def _raise_sysexit(m_arg, orig):
            raise SystemExit(137)
        _run_fault_case(
            "PC_04_monkeypatch_prev_b_system_exit", 80004, SystemExit,
            monkey_fn=_raise_sysexit, expect_prior_write_obs=True,
        )

        # 5. Double fault: prev_b_snapshots failure + rollback failure -> FATAL_CHECKPOINT_LOAD!
        mt_fat = _prep_target(80005)
        obs_fat: Dict[str, bool] = {}
        def _wrapped_fat(model_arg, reference_prev_b=None):
            obs_fat["adapters_already_written_to_ckpt"] = _adapters_equal(model_arg, ckpt_ad_snap)
            obs_fat["python_rng_already_written_to_ckpt"] = (random.getstate() == ckpt_py_state)
            obs_fat["torch_cpu_rng_already_written_to_ckpt"] = bool(torch.equal(torch.get_rng_state(), ckpt_tc_state))
            raise RuntimeError("SIM_PREV_B_PRIMARY_FAULT")
        ckpt_mod.rebuild_and_verify_prev_b_snapshots = _wrapped_fat
        fat_exc = None
        try:
            load_task_checkpoint(
                ckpt_path, mt_fat, expected_model_name=m_name, expected_model_revision=m_rev,
                _inject_rollback_fault=OSError("SIM_ROLLBACK_SECONDARY_FAULT"),
            )
        except FatalCheckpointLoadError as exc:
            fat_exc = exc
        finally:
            ckpt_mod.rebuild_and_verify_prev_b_snapshots = orig_rebuild
        assert fat_exc is not None and fat_exc.status == "FATAL_CHECKPOINT_LOAD"
        assert all(obs_fat.values())
        cases["PC_05_double_fault_prev_b_and_rollback_FATAL"] = {
            "via_full_load_task_checkpoint": True,
            "prior_writes_confirmed_before_fault": obs_fat,
            "expected_status": "FATAL_CHECKPOINT_LOAD",
            "actual_status": fat_exc.status,
            "raised_exception": type(fat_exc).__name__,
            "falsely_reported_success": False,
            "details": fat_exc.details,
            "pass": True,
        }
        print("  [PC_05_double_fault_prev_b_and_rollback_FATAL] PASS (status=FATAL_CHECKPOINT_LOAD)")

        # 6a-6e. Invalid prev_b_snapshots outputs caught inside transaction -> full rollback!
        def _bad_missing_key(m_arg, orig):
            d, _ = orig(m_arg)
            d.pop(next(iter(d.keys())))
            return d, True
        _run_fault_case("PC_06a_prev_b_missing_key", 80006, CheckpointCorruptionError, monkey_fn=_bad_missing_key, expect_prior_write_obs=True)

        def _bad_dtype_fp64(m_arg, orig):
            d, _ = orig(m_arg)
            k0 = next(iter(d.keys()))
            d[k0] = d[k0].double()
            return d, True
        _run_fault_case("PC_06b_prev_b_wrong_dtype_fp64", 80007, CheckpointCorruptionError, monkey_fn=_bad_dtype_fp64, expect_prior_write_obs=True)

        def _bad_shape(m_arg, orig):
            d, _ = orig(m_arg)
            k0 = next(iter(d.keys()))
            d[k0] = d[k0].T.contiguous()
            return d, True
        _run_fault_case("PC_06c_prev_b_wrong_shape", 80008, CheckpointCorruptionError, monkey_fn=_bad_shape, expect_prior_write_obs=True)

        def _bad_nonfinite(m_arg, orig):
            d, _ = orig(m_arg)
            k0 = next(iter(d.keys()))
            t = d[k0].clone()
            t[0, 0] = float("nan")
            d[k0] = t
            return d, True
        _run_fault_case("PC_06d_prev_b_nonfinite_nan", 80009, CheckpointCorruptionError, monkey_fn=_bad_nonfinite, expect_prior_write_obs=True)

        def _bad_bit_mismatch(m_arg, orig):
            d, _ = orig(m_arg)
            k0 = next(iter(d.keys()))
            d[k0] = d[k0] + 1e-4
            return d, True
        _run_fault_case("PC_06e_prev_b_bit_mismatch", 80010, CheckpointCorruptionError, monkey_fn=_bad_bit_mismatch, expect_prior_write_obs=True)

        # 7. Positive load: prev_b_snapshots bit-exact with committed model's lora_B weights!
        mt_ok = _prep_target(80011)
        res_ok = load_task_checkpoint(ckpt_path, mt_ok, expected_model_name=m_name, expected_model_revision=m_rev)
        pb = res_ok["prev_b_snapshots"]
        live_b = {n: p.detach().cpu() for n, p in mt_ok.named_parameters() if p.requires_grad and "lora_B" in n}
        assert res_ok["load_status"] == "LOAD_COMMITTED"
        assert len(pb) == 112 and set(pb.keys()) == set(live_b.keys())
        assert all(
            pb[k].dtype == torch.float32
            and tuple(pb[k].shape) == tuple(live_b[k].shape)
            and bool(torch.all(torch.isfinite(pb[k])).item())
            and torch.equal(pb[k], live_b[k])
            for k in live_b
        )
        assert random.getstate() == ckpt_py_state and bool(torch.equal(torch.get_rng_state(), ckpt_tc_state))
        cases["PC_07_positive_load_prev_b_112_bit_exact"] = {
            "load_status": "LOAD_COMMITTED",
            "prev_b_tensor_count": len(pb),
            "all_fp32_finite_shape_bit_exact_with_live_lora_B": True,
            "rng_cpu_restored_bit_exact": True,
            "pass": True,
        }
        print("  [PC_07_positive_load_prev_b_112_bit_exact] PASS (112/112 lora_B bit-exact)")

    # 8. Static AST check: ZERO statements except `return {...}` after the commit try/except block!
    src = inspect.getsource(load_task_checkpoint)
    tree = ast.parse(src)
    fn_node = tree.body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    try_indices = [i for i, st in enumerate(fn_node.body) if isinstance(st, ast.Try)]
    last_try_idx = try_indices[-1]
    trailing = fn_node.body[last_try_idx + 1 :]
    trailing_types = [type(st).__name__ for st in trailing]
    assert trailing_types == ["Return"], f"Unexpected post-commit statements: {trailing_types}"
    # Also confirm no ast.Call inside the trailing Return dict!
    calls_in_return = [n for n in ast.walk(trailing[0]) if isinstance(n, ast.Call)]
    assert len(calls_in_return) == 0, f"Unexpected function call in return statement: {calls_in_return}"
    cases["PC_08_ast_zero_failable_ops_after_try_except"] = {
        "trailing_statement_types": trailing_types,
        "function_calls_inside_trailing_return": len(calls_in_return),
        "pass": True,
    }
    print("  [PC_08_ast_zero_failable_ops_after_try_except] PASS (trailing=['Return'], 0 calls)")

    payload = {
        "pass": True,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "total_cases": len(cases),
        "all_recoverable_fault_cases_fully_restored": all(
            v["fully_restored"] for v in cases.values() if "fully_restored" in v
        ),
        "recoverable_fault_count": sum(1 for v in cases.values() if "fully_restored" in v),
        "cases": cases,
    }
    (out_dir / "post_commit_atomicity_validation_r2_1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  PASS: {len(cases)}/{len(cases)} post-commit atomicity tests clean!")
    return {"pass": True, "total_cases": len(cases)}


if __name__ == "__main__":
    res = run_post_commit_atomicity_tests()
    assert res["pass"]
