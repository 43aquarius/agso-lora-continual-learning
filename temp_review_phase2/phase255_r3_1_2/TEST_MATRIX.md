# Phase 2.5.5-R3.1.2 测试矩阵

所有测试均在无 GPU 的纯 CPU 环境下执行，各套件按独立口径分别报告，**不把重叠类别做机械累加**。

## 1. R3.1.2 新增与专项验证套件

| 套件类别 | 文件 / 脚本 | 样本 / 用例数 | 结果 | 原始日志 |
| :--- | :--- | :--- | :--- | :--- |
| R3.1.1 缺陷双线程确定性复现 | 只读加载 R3.1.1 复现脚本 | 1 项双线程复现 | **已复现**（`bug_reproduced=true`） | `logs/r311_bug_reproduction.log` |
| 状态机并发隔离单元测试（Section 5.A–5.D） | `test_state_machine_lock_timeout_isolation.py`、`test_state_machine_coordinator_ownership.py`、`test_invalid_state_transition_blocks_clear.py`、`test_concurrent_cleanup_state_isolation.py` | 18 项 | **18/18 PASS** | `logs/state_machine_concurrency.log` |
| 锁序与死锁单元测试（R3.1.2 独立套件） | `test_lock_order_and_deadlock_r312.py` | 5 项 | **5/5 PASS** | `logs/deadlock_tests.log` |
| R3.1.2 确定性单元测试去重合计 | `phase255_r3_1_2/tests/test_*.py`（5 个模块） | **23 项** | **23/23 PASS** | `logs/test_execution.log` |
| R3.1.2 故障注入套件（基线 18 项 + 新增 9 项） | `tests/run_fault_injections_r312.py`（FI-01..FI-27） | **27 项** | **27/27 PASS** | `logs/fault_injection.log` |
| R3.1.2 并发压测套件（3 组 × 1000 次） | `tests/run_concurrency_stress_r312.py` | **3 组 × 1000 次** | **3/3 PASS** | `logs/concurrency_stress.log` |

## 2. 故障注入关键场景核对（含 FI-15 口径修正与 FI-19..FI-27）

| 编号 | 场景名称 | `clear_api_call_count` | `clear_api_succeeded_count` | 最终状态 | 结果 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| FI-01..FI-14 | R3.1.1 基线故障注入场景（流/Token/Worker/事务/闸门） | 依场景 `0` 或 `1` | 依场景 `0` 或 `1` | `IDLE` | **14/14 PASS** |
| **FI-15** | **清理 API 抛出异常（口径修正）** | **`1`（已调用）** | **`0`（抛异常失败）** | `IDLE` | **PASS** |
| FI-16..FI-18 | R3.1.1 基线并发与健康检查场景 | 依场景 `0` 或 `1` | 依场景 `0` 或 `1` | `IDLE` | **3/3 PASS** |
| FI-19 | 线程 A 在 `CRITICAL_SECTION`，线程 B 锁超时 | `1`（仅 A） | `1`（仅 A） | `IDLE` | **PASS** |
| FI-20 | 线程 A 在 `CLEARING`，线程 B 锁超时 | `1`（仅 A） | `1`（仅 A） | `IDLE` | **PASS** |
| FI-21 | 1 持锁清理线程 vs 4 并发锁超时线程 | `1`（仅 Owner） | `1`（仅 Owner） | `IDLE` | **PASS** |
| FI-22 | 状态机注入为 `ABORTED` 后尝试清理 | `0` | `0` | `IDLE` | **PASS** |
| FI-23 | 状态机注入为 `IDLE`/`VALIDATING` 后尝试清理 | `0` | `0` | `IDLE` | **PASS** |
| FI-24 | 状态机注入为 `UNKNOWN`/非法损坏对象后尝试清理 | `0` | `0` | `IDLE` | **PASS** |
| FI-25 | 同线程重入清理 + 伪造 Token 并发干扰 | `1`（仅外层合法调用） | `1` | `IDLE` | **PASS** |
| FI-26 | 未持 `_coord_lock` 外部直接调用状态机写方法 | `0`（干扰被拒） | `0` | `IDLE` | **PASS** |
| FI-27 | 锁超时后紧接着下一次合法授权清理恢复能力 | `2`（两次合法清理） | `2` | `IDLE` | **PASS** |

## 3. 3 × 1000 次并发压测结果明细（`logs/concurrency_stress.log`）

| 压测分组 | 迭代次数 | 耗时 | 关键指标 | 非法迁移数 | 最大清理并发度 | 最终状态 | 结果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Group 1: 基础并发压测 | 1000 | `0.277s` | `auth_granted=1000`, `clear_succeeded=1000`, `tx_completed=1000`, `worker_completed=200`, `stream_ops=1000` | `0` | `1` | `IDLE` | **PASS** |
| Group 2: 状态机竞争压测 | 1000 | `0.062s` | `clear_calls=500`, `clear_succeeded=490`, `clear_api_exceptions=10`, `unauthorized_sm_blocked=1000`, `state_reads=1000` | `0` | `1` | `IDLE` | **PASS** |
| Group 3: 锁超时 vs 清理压测 | 1000 | `0.711s` | `owner_clears_ok=1000`, **`competitor_lock_timeouts=3930`**, `competitor_other_refusals=1070`, `clear_calls=1000`, `clear_ok=1000` | `0` | `1` | `IDLE` | **PASS** |

## 4. 历史阶段全量回归测试（`logs/regression.log`）

| 历史阶段 | 回归套件 | 规模 | 结果 |
| :--- | :--- | :--- | :--- |
| Phase 2.5.5-R3 | 原 CPU 单元测试 | 9 项 | **9/9 PASS** |
| Phase 2.5.5-R3.1 | 原 CPU 单元测试 | 44 项 | **44/44 PASS** |
| Phase 2.5.5-R3.1 | 原故障注入 + 变异测试 | 12 项 FI + 3 项 Mutation | **12/12 FI + 3/3 Mut PASS** |
| Phase 2.5.5-R3.1.1 | 原 CPU 单元测试 | 41 项 | **41/41 PASS** |
| Phase 2.5.5-R3.1.1 | 原故障注入套件 | 18 项 FI | **18/18 PASS** |
| Phase 2.5.5-R3.1.1 | 原并发压测套件 | 1000 次迭代 | **PASS** |
