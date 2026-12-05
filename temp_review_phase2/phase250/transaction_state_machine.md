# Phase 2.5.0 — 事务状态机与故障恢复设计规范

本文档定义 `M5TransactionalStepManager` 与 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 对接时的完整单步事务状态机、快照契约、`BaseException` 传播规则、Phase 2.4.4 `TX7` 缺陷修复方案，以及基于真实代码现状的 Checkpoint 恢复策略。

## 1. 事务边界与受管状态对象

单个 optimizer step 事务包裹 `train_loop4.py` **L501（`clip_grad_norm_` 之后）至 L504（`optimizer.zero_grad`）**：

| 状态类别 | 具体对象 | 快照时机 | 快照位置（建议） | 单模块回滚恢复 | 全步中止回滚恢复 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **中间层 LoRA 权重** | `lora_A`, `lora_B`（Qwen 56 / SmolLM2 48 模块，FP32） | L501 后、L502 前 | CPU RAM (`22.09 MB` / `21.00 MB`) | 仅故障模块 | 全部恢复 |
| **非中间层 LoRA 权重** | `lora_A`, `lora_B`（Qwen 56 / SmolLM2 48 模块，FP32） | L501 后、L502 前 | CPU RAM (`22.09 MB` / `21.00 MB`) | 不回滚（保持提交） | 全部恢复 |
| **AdamW 内部状态** | `opt.state[p]`（`step`, `exp_avg`, `exp_avg_sq`，含首步 `None` 态） | L501 后、L502 前 | CPU RAM（mid `44.19 MB` / all `88.38 MB`） | 仅故障模块（`None` 时 `pop`） | 全部恢复 |
| **Scheduler 状态** | `scheduler.state_dict()` **+ 显式 `pg_lrs`** | L501 后、L502 前 | CPU 内存（`< 4 KB`） | 不回滚（正常推进） | 恢复 `state_dict` **并显式回写 `pg["lr"]`** |
| **GradScaler 状态** | 方案 A：**不使用**；方案 B（未来）：真实 `scaler.state_dict()` | L501 后、L502 前 | CPU 内存（`< 1 KB`） | 不回滚（顺延至循环末 `update`） | 恢复 `state_dict` |
| **梯度 `.grad`** | 全部 `trainable_params` 的 `.grad` | — | `finally:` 统一释放 | `zero_grad(set_to_none=True)` | `zero_grad(set_to_none=True)` |
| **训练控制元数据** | `(run_id, t_idx, epoch, b_start, opt_step_idx)` | L501 后 | 日志字典（只读） | 记录至 JSONL 审计日志 | 记录至 JSONL 审计日志 |
| **RNG 状态** | `random` / `torch` / `torch.cuda` RNG | **不快照** | 明确声明为非原子状态 | 不倒带（记录回滚步） | 不倒带（记录中止步） |
| **历史锚点库** | `FactoredAnchorBank`（宽 $2r$ FP64） | Task 末独立边界（L510） | CPU RAM（3 锚点 `265.12 MB`） | 步内只读，永不修改 | 步内只读，永不修改 |

> **关键约束**：`PyTorch LambdaLR.load_state_dict()` 不会自动回写 `optimizer.param_groups[i]["lr"]`（Phase 2.4.3 实测踩坑），因此全步恢复时**必须**同时执行 `for pg, lr_v in zip(opt.param_groups, pg_lrs): pg["lr"] = lr_v`。

## 2. 事务状态机图

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FATAL_LOCKED: "execute_step() when healthy==False"
    IDLE --> PREPARE: "execute_step() entry check PASS"
    PREPARE --> SNAPSHOT: "clip_grad_norm_ done"
    SNAPSHOT --> OPTIMIZER_STEP: "all 112/96 params + AdamW + sched snapped"
    OPTIMIZER_STEP --> M5_SOLVE: "t_idx > 0 and anchor_bank non-empty"
    OPTIMIZER_STEP --> SCHEDULER_STEP: "t_idx == 0 (no anchors)"

    M5_SOLVE --> FP32_WRITEBACK: "PASS_FEASIBLE & activated"
    M5_SOLVE --> COMMIT_MODULE: "PASS_FEASIBLE & !activated (noop/pre-feasible)"
    M5_SOLVE --> SINGLE_ROLLBACK: "FAIL_RANK / FAIL_INFEASIBLE / FAIL_NUMERICAL / FAIL_POSTCHECK / Exception"

    FP32_WRITEBACK --> FP32_READBACK: "copy_ FP32 succeeded"
    FP32_WRITEBACK --> SINGLE_ROLLBACK: "non-finite or copy_ Exception"

    FP32_READBACK --> POSTCHECK: "readback A_actual, B_actual -> FP64"
    POSTCHECK --> ADAMW_STATE_SYNC: "unchanged _postcheck_diag PASS"
    POSTCHECK --> SINGLE_ROLLBACK: "FAIL_POSTCAST or FAIL_NUMERICAL"

    ADAMW_STATE_SYNC --> COMMIT_MODULE: "S1 noop or S3c/S3f FP32 write OK"
    ADAMW_STATE_SYNC --> SINGLE_ROLLBACK: "state mutation Exception"

    SINGLE_ROLLBACK --> VERIFY_SINGLE_RESTORE: "restore B, A, opt.state"
    VERIFY_SINGLE_RESTORE --> COMMIT_MODULE: "bit-exact OK (mark ROLLED_BACK)"
    VERIFY_SINGLE_RESTORE --> WHOLE_STEP_BEST_EFFORT_FATAL: "restore threw or mismatch (TX7 FIX)"

    COMMIT_MODULE --> M5_SOLVE: "next mid_layer module"
    COMMIT_MODULE --> SCHEDULER_STEP: "all mid_layer modules finished"

    SCHEDULER_STEP --> COMMIT: "scheduler.step() [+ optional scaler.update()]"
    SCHEDULER_STEP --> WHOLE_STEP_ROLLBACK: "scheduler Exception"
    COMMIT --> COMMITTED_ALL: "rolled_back_ids empty"
    COMMIT --> PARTIAL_COMMIT_CLEAN_ROLLBACK: "rolled_back_ids non-empty"

    OPTIMIZER_STEP --> WHOLE_STEP_ROLLBACK: "BaseException / unexpected step Exception"
    M5_SOLVE --> WHOLE_STEP_ROLLBACK: "KeyboardInterrupt / SystemExit / mid-loop abort"
    FP32_WRITEBACK --> WHOLE_STEP_ROLLBACK: "KeyboardInterrupt / SystemExit"
    ADAMW_STATE_SYNC --> WHOLE_STEP_ROLLBACK: "KeyboardInterrupt / SystemExit"

    WHOLE_STEP_ROLLBACK --> VERIFY_ALL_RESTORE: "best-effort restore all modules + sched + pg_lrs + scaler"
    VERIFY_ALL_RESTORE --> CLEAN_STEP_ROLLBACK: "all 24/112 restored bit-exact"
    VERIFY_ALL_RESTORE --> FATAL_CORRUPTED: "any module/sched/scaler failed"

    WHOLE_STEP_BEST_EFFORT_FATAL --> FATAL_CORRUPTED: "best-effort restore other modules, latch FATAL"

    COMMITTED_ALL --> IDLE: "finally: zero_grad(set_to_none=True)"
    PARTIAL_COMMIT_CLEAN_ROLLBACK --> IDLE: "finally: zero_grad(set_to_none=True)"
    CLEAN_STEP_ROLLBACK --> IDLE: "finally: zero_grad(set_to_none=True); re-raise BaseException"
    FATAL_CORRUPTED --> FATAL_LOCKED: "finally: zero_grad; raise FatalTransactionError or BaseException"
```

## 3. 逐场景故障处理矩阵（覆盖全部 9 类必需场景）

| 场景 | 触发条件 | 恢复动作 | 最终事务状态 | 异常传播规则 | `healthy` / Step N+1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 正常提交** | 全部中间层 `FP32_COMMIT_PASS` | 推进 `scheduler.step()`（及可选 `scaler.update()`）；`finally` 清梯度 | `COMMITTED_ALL` | 无异常 | `True` / 允许 |
| **2. 求解失败** | `FAIL_RANK` / `FAIL_INFEASIBLE` / `MARGIN_EXCESS_PERTURBATION` / `MARGIN_FIXPOINT_NONCONVERGENT` / 求解 `RuntimeError` | 仅恢复该模块 `B, A, opt.state` 并逐位校验；其余模块继续 | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | 吸收为模块级回滚记录 | `True` / 允许 |
| **3. 写入失败** | FP32 转换非有限或 `m["A"].copy_` 抛出 `Exception` | 仅恢复该模块 `B, A, opt.state` 并逐位校验 | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | 吸收为模块级回滚记录 | `True` / 允许 |
| **4. 回读/后验失败** | `FAIL_POSTCAST` 或 `READBACK_NONFINITE` | 仅恢复该模块 `B, A, opt.state`（0 违约参数残留）并逐位校验 | `PARTIAL_COMMIT_CLEAN_ROLLBACK` | 吸收为模块级回滚记录 | `True` / 允许 |
| **5. Scheduler 失败** | `scheduler.step()` 抛出 `Exception` | 触发 `_restore_all_best_effort()` 恢复全部模块 + `scheduler` + `pg_lrs` + `scaler` | `CLEAN_STEP_ROLLBACK`（若恢复失败→`FATAL_CORRUPTED`） | 抛出或返回中止记录 | 恢复全过则 `True` / 否则锁定 |
| **6. 单模块回滚失败（TX7 修复版）** | `_restore_single()` 抛出异常或逐位校验不匹配 | **先**将其加入 `corrupted_module_ids`，**再**对**其余全部非损坏模块 + `scheduler` + `pg_lrs` + `scaler`** 执行 best-effort 回滚并逐位核验；任何追加失败一并记入 `corrupted_module_ids` | **`FATAL_CORRUPTED`** | 若原异常为非 `Exception` 的 `BaseException` 则重抛之，否则抛 `FatalTransactionError` | **`False` / 统一入口拒绝** |
| **7. 多模块回滚失败** | `_restore_all_best_effort()` 中 1 个或多个模块恢复失败 | **不中途 abort**，遍历完所有剩余模块尽最大努力恢复；逐一记录所有失败 ID 至 `corrupted_module_ids` | **`FATAL_CORRUPTED`** | 抛 `FatalTransactionError`（若含 `BaseException` 则优先重抛） | **`False` / 统一入口拒绝** |
| **8. `KeyboardInterrupt`** | 循环内或回滚期间触发 `SIGINT` | 跳过单模块 `except Exception`，直达 `except BaseException` 执行全步 best-effort 恢复；`finally` 清梯度 | 全恢复→`CLEAN_STEP_ROLLBACK`；有失败→`FATAL_CORRUPTED` | **必须原样重抛 `KeyboardInterrupt`，严禁吞掉** | 全恢复 `True` / 有失败 `False` |
| **9. `SystemExit`** | 循环内或回滚期间触发 `SystemExit(code)` | 同上执行全步 best-effort 恢复；`finally` 清梯度 | 全恢复→`CLEAN_STEP_ROLLBACK`；有失败→`FATAL_CORRUPTED` | **必须原样重抛 `SystemExit`，严禁吞掉** | 全恢复 `True` / 有失败 `False` |

## 4. Phase 2.4.4 `TX7` 审计发现与强制修复规范

经静态逐行核对 `temp_review_phase2/phase244/verify_phase244.py`：
1. **测试断言空洞（`L2033–2049`）**：`non_corrupted_ok` 初始化为 `True`，四个 `if` 分支仅覆盖 `whole_step_base_exc`、`whole_step_runtime`、`fatal_multi_partial`、`fatal_base_exc_rb`、`single_recoverable`，**遗漏了 `sc_kind == "fatal_single"`（`TX7`）**，导致 `non_corrupted_bit_exact=True` 未经任何实际断言即输出。
2. **回滚范围不足（`L1130–1135, L1153–1154`）**：`TX7` 中单模块恢复失败后立即 `_latch_fatal([mid])` 并抛出 `FatalTransactionError`，而外层 `L1153 except FatalTransactionError: raise` 直接绕过了 `_restore_all_best_effort()`，导致 `restored_of_24 = 0`（模块 0 已 M5 提交、模块 1 半恢复、模块 2..23 停留在未经 M5 检查的 post-`opt.step()` 状态、`scaler` 已提前递增）。
3. **有效部分**：`mgr.healthy=False`、`mgr.state="FATAL_CORRUPTED"`、`corrupted_module_ids=[tgt_id]`、`grads_cleared=True` 及统一入口 `execute_step()` 拒绝 Step N+1 **均已生效**。
4. **下一阶段（CPU 原型）强制修复**：
   - 将 `scaler.update()`（仅当方案 B 启用时）移至 `scheduler.step()` 同位（M5 循环之后）。
   - 单模块回滚失败后，先对 `m["id"] != failed_mid` 的全部模块 + `scheduler` + `pg_lrs` + `scaler` 执行 `_restore_all_best_effort()`，再锁存 `FATAL_CORRUPTED`。
   - 测试套件显式对 `fatal_single` 断言：`restored_of_24 == 23`、全部 23 个非损坏模块参数与 AdamW 状态逐位等于 `pre_snaps`、`scheduler` 与 `scaler` 逐位恢复。

## 5. Checkpoint 与 `FATAL_CORRUPTED` 恢复设计

- **真实代码现状（`train_loop4.py L588–589`）**：目前**仅在完整 4-task run 结束后**写出 `results_loop4.json`；**不存在**任何逐 step、逐 epoch 或逐 task 的模型权重 checkpoint。
- **不新增 checkpoint 时的恢复点**：若在 `T3` 第 30 步触发 `FATAL_CORRUPTED`，只能**丢弃内存中的 `model` 与 `optimizer`，从头重跑整个 4-task run**（基于 `results_loop4.json` 历史 T4 耗时：Qwen2.5-1.5B 约 `10.82–11.39 min/run`，SmolLM2-1.7B 约 `7.82–7.93 min/run`）。
- **推荐轻量级恢复方案（Task 边界 Checkpoint）**：
  - 逐 step 写盘（每步 `~133 MB` × 200 步 = `26.6 GB`）在 Kaggle I/O 上不可取且无必要（单 task 仅 50 步、`~2 min`）。
  - 建议仅在**每个 Task 结束、锚点构建完成后（L516）**保存一次轻量 LoRA+Anchor 检查点（无需保存 3 GB 冻结基座）：
    - LoRA `adapter` 权重（FP32，全 112 模块）：`44.19 MB`
    - `FactoredAnchorBank`（FP64，宽 $2r$，最多 3 个历史任务）：`88.38 ~ 265.12 MB`
    - `acc_matrix`、`free_matrix`、`t_idx` 元数据：`< 10 KB`
    - 总磁盘占用：**`~133–310 MB`（仅保留最新 1 份，原子 `tmp -> os.replace()` 覆盖写入）**。
  - 一旦某步进入 `FATAL_CORRUPTED`：严禁继续 Step N+1；立即终止当前 Task，新建干净 `model` + 重载 `t_idx - 1` 的 Task 边界检查点 + 重建全新 `AdamW`（与 `train_loop4.py` 每 Task 重建 `AdamW` 天然一致！）+ 重置新 `M5TransactionalStepManager` 实例，仅损失最多 1 个 Task（`~2 min`）而非整个 Run。
