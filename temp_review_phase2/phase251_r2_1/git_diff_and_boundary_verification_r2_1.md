# Phase 2.5.1-R2.1 — Git Diff 与保护边界核验报告

## 1. 基线与远端分支预检

在创建独立临时 worktree（`wt_phase251_r2_1`）之前，已完成本地与远端（`git ls-remote`）分支核对：

| 检查项 | 预期值 | 实测值 | 判定 |
| :--- | :--- | :--- | :---: |
| Repository | `43aquarius/agso-lora-continual-learning` | `43aquarius/agso-lora-continual-learning` | PASS |
| 工作分支 | `review/phase-2-2-temp` | `review/phase-2-2-temp` | PASS |
| 起始基线提交（Phase 2.5.1-R2） | `2a64780c6bb81b6f86a215d22c53c1330367594a` | `2a64780c6bb81b6f86a215d22c53c1330367594a`（本地与远端一致） | PASS |
| 其父提交（Phase 2.5.1-R1） | `ab40a3449efa499bf300d298c0b9715b33dcb0f3` | `ab40a3449efa499bf300d298c0b9715b33dcb0f3` | PASS |
| 受保护 `main` HEAD（本地 & 远端） | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | PASS |
| 主仓库工作区状态 | clean（空 `git status --short`） | clean | PASS |
| 生产源码 `train_loop4.py` Blob SHA | `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | PASS |
| 生产源码 `train_loop4.py` SHA-256 | `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | PASS |

## 2. 受保护路径隔离声明

本阶段所有 Git 变更**严格限定**为 `temp_review_phase2/phase251_r2_1/` 下的新增文件（`git diff --name-status HEAD~1 HEAD` 全部为 `A`）。以下受保护路径差异严格为 **`0`**：

- `main` 分支（无提交、无合并、无 force-push）
- `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 及整个 `kaggle_kernels/`
- `paper/`、`experiments/`、正式实验协议与注册表
- `temp_review_phase2/phase23*`、`phase24*`、`phase250/`、`phase251/`、`phase251_r1/`、`phase251_r2/`

## 3. 相对 R2 `cpu_prototype/` 的精确代码差异

`phase251_r2_1/cpu_prototype/` 中除 `checkpoint.py` 外，其余 6 个模块（`__init__.py`、`adamw_sync.py`、`m5_math.py`、`model_adapter.py`、`trainer.py`、`tx_manager.py`）与 R2 **逐字节相同**。`checkpoint.py` 仅包含两处定向补丁：

```diff
--- temp_review_phase2/phase251_r2/cpu_prototype/checkpoint.py
+++ temp_review_phase2/phase251_r2_1/cpu_prototype/checkpoint.py
@@ -115,7 +115,6 @@
     "tf_legacy_loss",
     "use_bfloat16",
     "torchscript",
-    "pruned_heads",
 })
 
 # Key behavioral fields documented for audit traceability (all retained automatically by full canonicalizer)
@@ -133,6 +132,7 @@
     "rms_norm_eps",
     "attention_dropout",
     "layer_types",
+    "pruned_heads",
     "rope_parameters",
     "rope_theta",
     "rope_scaling",
@@ -702,7 +702,7 @@
             "8. Validate adapter keys, float32 dtype, shapes, and finiteness",
             "9. Validate rng_mode & rng_state via isolated temp Random() & torch.Generator('cpu')",
             "10. Backup current live adapters + live global Python & PyTorch CPU RNG",
-            "11. Apply adapter copy_ -> apply target RNG -> verify final post-commit state",
+            "11. Apply adapter copy_ -> apply target RNG -> post-commit readback -> rebuild & validate prev_b_snapshots (keys/shape/dtype/finite/bit-exact)",
             "12. On ANY failure: rollback BOTH adapters AND global RNG bit-exact (or raise FATAL_CHECKPOINT_LOAD)",
         ],
     }
@@ -867,6 +867,7 @@
     # Test-only fault injection hooks for verifying atomic rollback & FATAL_CHECKPOINT_LOAD
     _inject_adapter_copy_fault: Optional[Tuple[int, BaseException]] = None,
     _inject_rng_apply_fault: Optional[Tuple[str, BaseException]] = None,
+    _inject_prev_b_rebuild_fault: Optional[BaseException] = None,
     _inject_rollback_fault: Optional[BaseException] = None,
 ) -> Dict[str, Any]:
@@ -1071,6 +1072,7 @@
     # Step 11: Transactional commit (Adapters + Process RNG + Post-commit verification)
     rng_restored_bit_exact = False
+    prev_b_rebuilt: Dict[str, torch.Tensor] = {}
     try:
@@ -1097,6 +1099,37 @@
             if not torch.equal(torch.get_rng_state(), validated_rng["torch_cpu"]):
                 raise CheckpointRNGError("Post-commit PyTorch CPU RNG readback mismatch")
 
+        # Phase 2.5.1-R2.1 Fix A: Rebuild & strictly validate prev_b_snapshots INSIDE the atomic transaction!
+        if _inject_prev_b_rebuild_fault is not None:
+            raise _inject_prev_b_rebuild_fault
+        prev_b_rebuilt, _ = rebuild_and_verify_prev_b_snapshots(model)
+        if not isinstance(prev_b_rebuilt, dict):
+            raise CheckpointCorruptionError("prev_b_snapshots rebuild did not return a dict")
+        expected_b_keys = {n for n in target_params if "lora_B" in n}
+        if set(prev_b_rebuilt.keys()) != expected_b_keys:
+            raise CheckpointCorruptionError(
+                f"prev_b_snapshots key mismatch: got {len(prev_b_rebuilt)}, expected {len(expected_b_keys)}"
+            )
+        for bn in sorted(expected_b_keys):
+            bt = prev_b_rebuilt[bn]
+            bp = target_params[bn]
+            if not isinstance(bt, torch.Tensor):
+                raise CheckpointCorruptionError(f"prev_b_snapshots[{bn}] is not a torch.Tensor")
+            if bt.dtype != torch.float32:
+                raise CheckpointCorruptionError(
+                    f"prev_b_snapshots[{bn}] dtype={bt.dtype}, expected torch.float32"
+                )
+            if tuple(bt.shape) != tuple(bp.shape):
+                raise CheckpointCorruptionError(
+                    f"prev_b_snapshots[{bn}] shape={tuple(bt.shape)}, expected {tuple(bp.shape)}"
+                )
+            if not bool(torch.all(torch.isfinite(bt)).item()):
+                raise CheckpointCorruptionError(f"prev_b_snapshots[{bn}] contains non-finite values")
+            if not torch.equal(bt.detach().cpu(), bp.detach().cpu()):
+                raise CheckpointCorruptionError(
+                    f"prev_b_snapshots[{bn}] is not bit-exact with committed lora_B weight"
+                )
+
     except BaseException as commit_exc:
@@ -1149,8 +1182,6 @@
             ) from commit_exc
         raise
 
-    prev_b_rebuilt, _ = rebuild_and_verify_prev_b_snapshots(model)
-
     return {
```

## 4. 算力与外部访问边界

- `GPU runs = 0`（`cuda_available = false`）
- `Kaggle Kernels = 0`
- 真实模型权重下载 = `0`
- 外部数据集下载 = `0`
- 生产代码修改 = `0`
- 正式实验 / GPU Pilot = 未启动
