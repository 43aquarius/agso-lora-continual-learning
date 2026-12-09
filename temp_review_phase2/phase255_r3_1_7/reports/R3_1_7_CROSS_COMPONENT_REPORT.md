# Phase 2.5.5-R3.1.7 跨组件联合安全审计报告

## 1. 审计覆盖的 10 个核心组件

1. `CleanupStateMachine`
2. `TransactionCoordinator`
3. `ManagedWorkerRegistry`
4. `ManagedStreamRegistry`
5. `WorkspaceClearBoundaryManager`
6. `WorkspaceClearAuthorization`（令牌与边界协调协议）
7. `WorkspaceClearAdapter`（`safe_clear_cublas_workspaces_v3`, `run_guarded_worker_and_clear_v3`）
8. `OrderedRLock`
9. `AdmissionGate`（三组件联合准入阻断）
10. `InternalCleanupCapability`

## 2. 联合安全不变量核验结果（`tests/test_cross_component_security.py`，16/16 PASS）

- **零测试替身与子类混入**：`WorkspaceClearBoundaryManager.__init__` 拒绝 `FaultyWorkerDouble`、`FaultyStreamDouble`、`FaultyTxDouble`；全部 6 个生产安全类均通过 `__init_subclass__` 封闭继承。
- **核心引用与边界标志不可变**：`_coord_lock`、`_state_machine`、`state_machine`、`worker_registry`、`stream_registry`、`tx_coordinator`、`_boundary_active`、`_in_critical_section`、`_active_owner_thread_id`、`_atomic_unregister_active` 全部拒绝 `setattr`/`delattr`。
- **持锁不等于业务授权**：持有真实 `_coord_lock` 时仍无法修改状态机 `_state`、无法修改 Worker `_workers`、无法在临界区外使用 Capability，也无法直接调用 `_atomic_unregister_under_coordinator_lock()`。
- **全组件 Fail-Closed 与异常恢复**：活动事务、可能存在未受管外部流、正在图捕获的 Stream、缺失图捕获探针的 Stream、异常退出 Worker、后端同步异常、清理 API 异常均触发严格 fail-closed；异常后锁栈清空、AdmissionGate 恢复开放、失败令牌不可重放，且后续合法清理正常成功。
- **清理中途并发攻击无生产钩子验证**（`tests/test_cleanup_midflight_attacks.py`）：改由测试侧 `SynchronizedTestBackend` 在 `get_clear_api()` 内部配合 `threading.Event` 构造确定性中途停留，5 个并发攻击线程全部受控阻断或线性化，清理完成且 `clear_api_call_count == 1`。
