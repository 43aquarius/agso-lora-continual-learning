# Phase 2.5.5-R3.1.5 测试矩阵与实测结果

## 1. 运行环境与诚实声明

- 执行模式：CPU-only（Python 3.11、PyTorch `2.15.0+cpu`、`gpu_used=false`、`cuda_available=false`、`cuda_certification_completed=false`），固定种子 `20261208`（详单见 `logs/environment.json`）。
- 测试工具链：VM 未安装 `pytest`（`pytest_installed=false`），全部测试使用 `python3 -m unittest` 与独立 Python 脚本执行。

## 2. 单元测试全量结果（23/23 PASS）

- 全量发现运行（`logs/full_test_execution.log`）：12 个测试文件共 **23/23 PASS**（0 失败、0 错误、耗时 0.026s）。
- 专项日志：`logs/state_injection_attack_matrix.log`（10/10）、`logs/attribute_write_attack.log`（1/1）、`logs/history_integrity.log`（5/5）、`logs/corrupted_state_attack.log`（1/1）。

## 3. 故障注入矩阵 R315-FI-01..08（8/8 PASS，`logs/fault_injection_r315.log`）

| 编号 | 注入场景 | 结果 | 关键验证 |
| :--- | :--- | :---: | :--- |
| R315-FI-01 | 状态验证异常（非法目标状态） | PASS | 抛 `InvalidStateTransitionError`，`state=IDLE`，`history_len=0` |
| R315-FI-02 | 迁移矩阵异常（不允许的状态迁移） | PASS | 拒绝 `IDLE->CLEARING`，`state=IDLE`，`history_len=0` |
| R315-FI-03 | 状态提交写入异常（`_write_state_atomic`） | PASS | 异常回滚，`state=IDLE`，`history_len=0` |
| R315-FI-04 | 历史记录提交异常（`_write_history_atomic`） | PASS | 原子回滚 `_state` 与 `_history`，无状态历史分歧 |
| R315-FI-05 | `corrupted` 终态锁死与绕过拒绝 | PASS | 迁移/reset/旧参数/授权全部拒绝 |
| R315-FI-06 | 清理回调异常与清理 API 异常（FI-15 口径） | PASS | 钩子异常 0 次调用；API 异常 `call_count=1`、`succeeded_count=0` |
| R315-FI-07 | 线程竞争异常与状态历史一致性 | PASS | 8 线程并发 600 条合法记录，0 错误，终态 `IDLE` |
| R315-FI-08 | 对象初始化异常（半初始化 fail-closed） | PASS | `is_initialized=False`，所有操作抛 `UninitializedStateMachineError` |

## 4. 五组并发压力测试（5/5 PASS，`logs/concurrency_stress_r315.log`，seed `20261208`）

| 压测组 | 并发规模 | 耗时 | 实测指标 | 结果 |
| :--- | :--- | :---: | :--- | :---: |
| 10.2.1 状态注入攻击压测 | 16 线程 × 100 轮 | 0.012s | `attacker_successes=0`，`blocked_attempts=8000`，`history_len=0` | PASS |
| 10.2.2 状态迁移竞争压测 | 16 线程 × 100 轮 | 0.056s | `legal_cycles=800`，`illegal_blocked=800`，`history_len=3200`（严格一致） | PASS |
| 10.2.3 合法状态操作压测 | 8 线程 × 1000 轮 | 0.436s | `full_cycles=2000`，`reads=6000`，`history_len=14000`（严格一致） | PASS |
| 10.2.4 非法状态与属性攻击压测 | 8 线程 × 1000 轮 | 0.040s | `attr_blocked=5230`，`illegal_blocked=2656`，`bm_ref_blocked=2729`，`history_len=0` | PASS |
| 10.2.5 清理与异常恢复竞争压测 | 8 线程 × 1000 轮 | 1.526s | `clears_ok=2394`，`hook_aborts=786`，`max_observed_clear_concurrency=1`，终态 `IDLE` | PASS |
