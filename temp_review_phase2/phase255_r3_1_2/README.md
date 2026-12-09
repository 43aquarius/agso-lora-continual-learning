# Phase 2.5.5-R3.1.2: 状态机并发隔离、锁超时安全与清理授权原子性修复

**最终状态**: `PASS_R3_1_2_CPU_STATE_MACHINE_CONCURRENCY`
**适用范围声明**: 本阶段所有验证均为 **CPU 模拟环境下的确定性单元测试、故障注入、锁序/死锁测试与 3×1000 次并发压力测试**（基于 `FakeCudaHarnessV3`）。本状态**不代表**真实 GPU/CUDA 多流、第三方 C++/CUDA 库内部流、DDP/FSDP 或生产环境已通过安全认证。

## 1. 背景与修复目标

在 Phase 2.5.5-R3.1.1（基线提交 `0e573f1211217462d3eef84be356466b5723207e`）复审中，我们确定性复现并定位了 5 项真实代码与报告缺陷：

1. **锁超时无锁篡改共享状态机**：`cleanup_critical_section()` 在 `_coord_lock.acquire(timeout=to)` 超时失败后，未持有 `_coord_lock` 却直接调用 `state_machine.abort()` 与 `reset_to_idle()`，破坏正在执行清理的持锁线程的状态机。
2. **状态迁移返回值未检查导致非法状态下仍执行 `clear_fn()`**：`workspace_clear_adapter.py` 与 `workspace_clear_authorization.py` 未强校验 `transition()` 返回值，导致共享状态机已被破坏为 `IDLE`/`ABORTED` 后仍继续调用清理 API（实测 `clear_api_call_count == 1`）。
3. **重入与伪造/过期 Token 路径误拆外层/活跃临界区**：重入调用或非持有者 Token 调用在 `finally` 中误重置 `_in_critical_section`、活跃 Token、状态机或准入闸门。
4. **未验证持有权即无条件撤销活跃边界**：`revoke_active_boundary` 未区分调用者是否为当前活跃边界持有者。
5. **FI-15 统计口径不一致**：R3.1.1 报告将 `clear_fn()` 抛出异常时的调用次数记为 `0 (failed)`，但底层 `FakeCudaHarnessV3` 实际已在抛异常前将 `clear_api_call_count` 递增至 `1`。

Phase 2.5.5-R3.1.2 在隔离目录 `temp_review_phase2/phase255_r3_1_2/` 下完成全部代码加固、全量复验与文档归档，同时保持 `main`、训练脚本 `train_loop4.py` 及全部历史阶段目录零修改。

## 2. 目录结构

- `diagnostics/`: R3.1.2 加固版 6 个核心模块
  - `cleanup_state_machine.py`: `OrderedRLock`、`StateMachineOwnershipError`、`InvalidStateTransitionError`、`CleanupStateMachine`（强制绑定 `_owner_lock`、`transition_or_raise()`、`assert_state_is()`、损坏状态 fail-closed）
  - `worker_registry.py`: 托管工作线程注册表（Level 2 叶子锁）
  - `stream_registry.py`: 托管 Stream 注册表（Level 2 叶子锁 + 快照后版本号一致性复核）
  - `workspace_clear_authorization.py`: 边界协调器（Level 1 `_coord_lock`、`owns_active_lifecycle` 生命周期归属、超时/重入/外来 Token 零副作用、`revoke_token_if_active()`）
  - `workspace_clear_adapter.py`: 原子化清理适配器（强校验 `CRITICAL_SECTION -> CLEARING` 迁移与状态断言、区分 `clear_api_call_count` 与 `clear_api_succeeded_count`）
  - `__init__.py`
- `tests/`: R3.1.2 测试套件
  - `test_state_machine_lock_timeout_isolation.py`
  - `test_state_machine_coordinator_ownership.py`
  - `test_invalid_state_transition_blocks_clear.py`
  - `test_concurrent_cleanup_state_isolation.py`
  - `test_lock_order_and_deadlock_r312.py`
  - `run_fault_injections_r312.py`（27 项故障注入：FI-01..FI-18 基线含 FI-15 口径修正 + FI-19..FI-27 新增场景）
  - `run_concurrency_stress_r312.py`（3 组 × 1000 次高并发压测）
- `logs/`: 原始执行日志与环境快照
  - `r311_bug_reproduction.log`（R3.1.1 缺陷双线程确定性复现轨迹）
  - `state_machine_concurrency.log`（18/18 PASS）
  - `deadlock_tests.log`（5/5 PASS）
  - `fault_injection.log`（27/27 PASS）
  - `concurrency_stress.log`（3×1000 PASS）
  - `test_execution.log`（R3.1.2 汇总执行日志）
  - `regression.log`（R3 / R3.1 / R3.1.1 全部历史回归日志）
  - `environment.json`
- 文档与校验文件:
  - `R3_1_2_REAUDIT.md`
  - `IMPLEMENTATION_DESIGN.md`
  - `STATE_MACHINE_CONCURRENCY_ANALYSIS.md`
  - `LOCK_ORDER_ANALYSIS.md`
  - `SAFETY_GUARANTEES_AND_LIMITATIONS.md`
  - `TEST_MATRIX.md`
  - `TEST_RESULTS.json`
  - `PHASE_2_5_5_R3_1_2_FINAL_REPORT.md`
  - `SHA256SUMS`

## 3. 复现命令（只读 CPU 执行）

```bash
export PYTHONDONTWRITEBYTECODE=1
BASE=temp_review_phase2/phase255_r3_1_2

# R3.1.2 全部确定性单元测试（23 项）
PYTHONPATH="$BASE" python3 -m unittest discover -s "$BASE/tests" -p "test_*.py" -v

# R3.1.2 全部 27 项故障注入
PYTHONPATH="$BASE" python3 "$BASE/tests/run_fault_injections_r312.py"

# R3.1.2 3x1000 并发压测
PYTHONPATH="$BASE" python3 "$BASE/tests/run_concurrency_stress_r312.py"

# 校验完整性
(cd "$BASE" && sha256sum -c SHA256SUMS)
```
