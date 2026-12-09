# Phase 2.5.5-R3.1.8 跨组件安全回归报告

## 1. 覆盖的 10 个核心组件

`CleanupStateMachine`、`TransactionCoordinator`、`ManagedWorkerRegistry`、`ManagedStreamRegistry`、`WorkspaceClearBoundaryManager`、`WorkspaceClearAuthorization`（模块级协同）、`WorkspaceClearAdapter`、`OrderedRLock`、`AdmissionGate`（三路门控）、`InternalCleanupCapability`。

## 2. 18 项回归检查项实测映射（`logs/05_cross_component_regression.log`，11/11 PASS）

| 回归项 | 验证测试方法 | 实测结果 |
| :--- | :--- | :---: |
| 1. 状态机非法转换 | `test_e01_state_machine_illegal_transition_refused` | PASS |
| 2. 状态机损坏后 Fail-Closed | `test_e02_state_machine_corrupted_fail_closed` | PASS |
| 3–7. Token 失效/消费/撤销/过期/Capability 重放 | `test_e03_e04_e05_e06_e07_token_and_capability_lifecycle_invariants` | PASS |
| 8. 清理中途异常恢复 | `test_e08_mid_cleanup_exception_recovery` | PASS |
| 9–10. 并发撤销与并发注销 | `test_e09_e10_concurrent_revocation_and_unregistration` | PASS |
| 11. Worker 未退出拒绝 | `test_e11_worker_not_exited_refused` | PASS |
| 12. Stream 同步失败拒绝 | `test_e12_stream_sync_failure_refused` | PASS |
| 13. Graph Capture 状态 UNKNOWN 拒绝 | `test_e13_graph_capture_unknown_refused` | PASS |
| 14. AdmissionGate 关闭拒绝三路写入 | `test_e14_admission_gates_closed_during_boundary` | PASS |
| 15–16. 锁获取顺序与锁释放顺序违反 | `test_e15_e16_lock_acquisition_and_release_order_violations` | PASS |
| 17–18. 线程退出/资源一致性与历史 R3.1.5–R3.1.7 不变量 | `test_e17_e18_guarded_worker_and_clear_end_to_end_cpu` + `test_ast_scanner_regression.py` | PASS |

## 3. 8 组并发压力测试结果（`logs/09_concurrency_stress_r318.log`，固定种子 `20261208`）

全部 8 组并发压力套件（涵盖真实 CS 与撤销 Barrier 竞争、TTL 到期与注销并发、并发双重注销、准入门控洪泛、多方授权争抢、异常退出与撤销竞争、跨事务重放、完整适配器清理周期）全部通过：`all_passed=true`、`threads_before=1`、`threads_after=1`、`orphan_threads=0`、耗时 `0.1073s`。
