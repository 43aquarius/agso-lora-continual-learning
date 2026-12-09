# Phase 2.5.5-R3.1.4 测试矩阵与实测结果

## 1. 执行环境与工具声明

- 运行环境：Python 3.11、PyTorch `2.15.0+cpu`、CPU-only（`cuda_available=false`，`gpu_used=false`），固定随机种子 `20261208`（详单见 `logs/environment.json`）。
- 测试运行器：VM 环境未安装 `pytest`（`pytest_installed=false`），全部测试严格使用 Python 标准库 `python3 -m unittest` 及独立脚本执行并落盘原始日志。

## 2. 验收门控 G1–G7 与单元测试矩阵（16/16 PASS）

| 门控 / 套件 | 用例数 | 结果 | 原始日志 |
| :--- | :---: | :---: | :--- |
| G1–G3, G6, G7, Attack I, Standalone 隔离（`test_first_binding_attack_matrix.py`） | 7 | 7/7 PASS | `logs/owner_lock_attack_matrix.log` |
| G4, G5, Attack H, Attack J, BM 半初始化（`test_boundary_manager_reference_immutability.py`） | 4 | 4/4 PASS | `logs/boundary_reference_attacks.log` |
| 构造失败注入专项（G6 + BM 半初始化） | 2 | 2/2 PASS | `logs/constructor_failure_injection.log` |
| R3.1.3 LIFO 与 R3.1.2 清理事务回归（`test_r313_lifo_and_cleanup_regression.py`） | 5 | 5/5 PASS | `logs/r313_regression.log` |
| 全量 `unittest discover`（`tests/test_*.py`） | 16 | 16/16 PASS | `logs/full_test_execution.log` |

## 3. 故障注入矩阵 R314-FI-01..10（10/10 PASS）

原始日志：`logs/fault_injection_r314.log`，汇总结构化结果：`artifacts/TEST_RESULTS.json`。

| 编号 | 注入场景 | 结果 | 关键实测验证 |
| :--- | :--- | :---: | :--- |
| R314-FI-01 | 构造参数校验异常 | PASS | 无锁/双传/Level-2 全部在构造期拒绝 |
| R314-FI-02 | `BoundaryManager` 构造中 `owner_lock` 初始化异常 | PASS | `is_initialized=False`，后续授权抛 `UninitializedStateMachineError` |
| R314-FI-03 | `CleanupStateMachine` 内部 Level-2 锁初始化异常 | PASS | `is_initialized=False`，迁移调用抛 `UninitializedStateMachineError` |
| R314-FI-04 | `BoundaryManager` 注册表绑定阶段异常（`_initialized=True` 前） | PASS | `is_initialized=False`，访问 `state_machine` 抛 `UninitializedStateMachineError` |
| R314-FI-05 | 正常清理临界区中异常 | PASS | fail-closed 返回 `succeeded=False`，`clear_api_call_count=0`，锁与门控全部释放，状态回 `IDLE` |
| R314-FI-06 | 底层 `RLock.release()` 抛出 `OSError` | PASS | 线程锁栈保持完整无污染，重试释放后栈完全清空 |
| R314-FI-07 | 16 线程并发构造竞争 | PASS | 16 个 `BoundaryManager` 全部正确初始化且各自 `coord_lock` 唯一 |
| R314-FI-08 | 错误状态机引用替换攻击 | PASS | 公开属性与私有属性替换均被阻断，原始标识恒定 |
| R314-FI-09 | 错误协调锁引用替换攻击 | PASS | `_coord_lock`/`coord_lock` 替换被阻断，`owner_lock is _coord_lock` 恒成立 |
| R314-FI-10 | 清理 API 执行异常（FI-15 拆分口径） | PASS | `clear_api_invoked=True`、`succeeded=False`、`clear_api_call_count=1`、`clear_api_succeeded_count=0`、状态回 `IDLE` |

## 4. 四组并发压测矩阵（4/4 PASS，0 攻击者胜出）

原始日志：`logs/concurrency_stress_r314.log`（seed `20261208`）。

| 压测组 | 并发规模 | 耗时 | 关键实测指标 | 结果 |
| :--- | :--- | :---: | :--- | :---: |
| 11.3.1 构造与攻击并发压测 | 16 线程 × 100 轮 | 0.270s | `attacker_successes=0`，`blocked_attempts=11200`，0 错误 | PASS |
| 11.3.2 BM 正常状态机并发压测 | 8 线程 × 1000 轮 | 0.440s | `clears_ok=1256`，`auth_refused=6744`，`state_reads=8000`，`max_observed_clear_concurrency=1`，终态 `IDLE` | PASS |
| 11.3.3 锁 LIFO 与递归并发压测 | 8 线程 × 1000 轮 | 0.103s | `valid_cycles=4009`，`recursive_cycles=1982`，`non_lifo_blocked=4014`，`reverse_acquire_blocked=2009` | PASS |
| 11.3.4 清理 + 引用攻击 + 锁超时压测 | 8 线程 × 1000 轮 | 0.469s | `clears_succeeded=1319`，`ref_replace_blocked=6388`，`ownership_blocked=1588`，`lock_timeouts=186`，`illegal_transitions_recorded=0`，终态 `IDLE` | PASS |
