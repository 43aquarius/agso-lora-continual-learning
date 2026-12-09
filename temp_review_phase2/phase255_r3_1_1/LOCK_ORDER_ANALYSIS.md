# Phase 2.5.5-R3.1.1 锁顺序与死锁分析（LOCK_ORDER_ANALYSIS）

## 1. R3.1 旧实现锁拓扑与 AB-BA 循环等待路径

### 1.1 旧实现各锁清单

| 锁对象 | 所有者 | 保护状态 | 获取该锁的主要函数 | 持锁期间是否调用外部回调 | 持锁期间是否获取其他锁 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `BoundaryManager._lock` | `WorkspaceClearBoundaryManager` | `_epoch`、`_boundary_active`、`_active_token_*`、`_consumed_tokens`、`_revoked_tokens` | `acquire_authorization`、`validate_token`、`revoke_active_boundary`、`consume_and_release`、`_on_runtime_mutation` | 否 | **是**：调用 `tx_coordinator` 与 `worker_registry` 的全部方法 |
| `WorkerRegistry._lock` | `ManagedWorkerRegistry` | `_records`、`_admission_blocked`、`_mutation_listeners` | `start_managed_worker`、`_wrapped(finally)`、`join_worker`、`inspect_state`、`block_new_workers` | **是**：`_notify_mutation()` | **是（间接）**：经回调进入 `BoundaryManager._on_runtime_mutation()` 获取 `BoundaryManager._lock` |
| `TransactionCoordinator._lock` | `TransactionCoordinator` | `_active_tx_ids`、`_admission_blocked`、`_mutation_listeners` | `begin_transaction`、`end_transaction`、`inspect_state`、`block_new_transactions` | **是**：`_notify_mutation()` | **是（间接）**：经回调进入 `BoundaryManager._on_runtime_mutation()` 获取 `BoundaryManager._lock` |
| `StreamRegistry._lock` | `ManagedStreamRegistry` | `_streams`、`_registry_trusted`、`_unmanaged_external_streams_possible` | `register_stream`、`unregister_stream`、`inspect_all_streams_graph_capture`、`synchronize_managed_streams` | 否 | 否（但未受 `BoundaryManager` 协调保护） |

### 1.2 旧实现循环等待（Deadlock）路径

- **路径 1（Worker ↔ BoundaryManager 死锁）**：
  - 线程 A：`acquire_authorization()` 获取 `BoundaryManager._lock` → 等待 `WorkerRegistry._lock`（`inspect_state` / `block_new_workers`）。
  - 线程 B：`start_managed_worker()` 或 `_wrapped finally` 获取 `WorkerRegistry._lock` → 调用 `_notify_mutation()` → 等待 `BoundaryManager._lock`（`_on_runtime_mutation`）。
- **路径 2（Transaction ↔ BoundaryManager 死锁）**：
  - 线程 A：`acquire_authorization()` 获取 `BoundaryManager._lock` → 等待 `TransactionCoordinator._lock`（`inspect_state` / `block_new_transactions`）。
  - 线程 B：`begin_transaction()` 或 `end_transaction()` 获取 `TransactionCoordinator._lock` → 调用 `_notify_mutation()` → 等待 `BoundaryManager._lock`（`_on_runtime_mutation`）。

## 2. R3.1.1 新实现严格单向全序锁层次（无循环等待）

为从构造上彻底消除死锁，R3.1.1 强制执行以下**严格全局锁序（Strict Total Lock Order）**，并在测试中启用运行时锁序不变式检测器验证：

```text
Level 1 (最高层): WorkspaceClearBoundaryManager._coord_lock (支持获取超时)
   │
   ├──► Level 2a: TransactionCoordinator._lock      (叶子锁：绝不回调、绝不获取其他锁)
   ├──► Level 2b: ManagedWorkerRegistry._lock       (叶子锁：绝不回调、绝不获取其他锁)
   ├──► Level 2c: ManagedStreamRegistry._lock       (叶子锁：绝不回调、绝不获取其他锁)
   └──► Level 2d: CleanupStateMachine._lock         (叶子锁：绝不回调、绝不获取其他锁)
```

### 2.1 四条硬性不变式

1. **禁止持锁回调**：所有 Level 2 叶子锁（`TransactionCoordinator._lock`、`ManagedWorkerRegistry._lock`、`ManagedStreamRegistry._lock`、`CleanupStateMachine._lock`）在持有期间**严禁调用任何外部回调或获取任何其他锁**。
2. **严格同向获取**：当工作线程启动/退出、事务开始/结束、或 Stream 注册/注销/替换/状态变化需要与清理边界协调时，统一先在入口获取 `Level 1 (_coord_lock)`，再在内部获取对应的 `Level 2` 叶子锁，退出时反向释放（`Level 2` → `Level 1`）。任何线程都不会按 `Level 2 → Level 1` 反向获取锁。
3. **同级不嵌套**：Level 2a、2b、2c、2d 之间互不嵌套获取（例如 `acquire_authorization` 在持有 Level 1 后依次独立进入/退出 2a、2b、2c）。
4. **原子临界区与版本号耦合**：每次受控状态变更在 Level 1 保护下递增全局 `epoch` 与对应子注册表版本号；`cleanup_critical_section` 持续持有 Level 1 完成终检并执行 `clear_fn()`，确保既无死锁也无 TOCTOU 竞态窗口。
5. **可超时获取**：Level 1 协调锁支持 `acquire(timeout=...)`；若外部故障注入导致锁获取超时，清理流程立即转入 `ABORTED` 并返回 `REFUSED_LOCK_TIMEOUT`（`clear_api_call_count == 0`），绝不无限阻塞。
