# Phase 2.5.5-R3.1.2 锁序与死锁分析

## 1. 严格两级锁层级（Strict 2-Level Lock Hierarchy）

R3.1.2 保持并强化了全系统两级无环锁层级，所有锁均由 `OrderedRLock` 统一封装并在每次 `acquire()` 时对线程本地锁栈执行运行时偏序检查：

| 层级 | 锁对象 | 归属模块 | 允许嵌套规则 |
| :--- | :--- | :--- | :--- |
| Level 1 | `WorkspaceClearBoundaryManager._coord_lock` | `workspace_clear_authorization.py` | 可同锁重入；持有后可依次获取任一 Level 2 叶子锁 |
| Level 2（叶子） | `ManagedWorkerRegistry._lock` | `worker_registry.py` | 不可获取 Level 1 锁；不可嵌套其他 Level 2 叶子锁 |
| Level 2（叶子） | `ManagedStreamRegistry._lock` | `stream_registry.py` | 不可获取 Level 1 锁；不可嵌套其他 Level 2 叶子锁 |
| Level 2（叶子） | `TransactionCoordinator._lock` | `workspace_clear_authorization.py` | 不可获取 Level 1 锁；不可嵌套其他 Level 2 叶子锁 |
| Level 2（叶子） | `CleanupStateMachine._lock` | `cleanup_state_machine.py` | 不可获取 Level 1 锁；不可嵌套其他 Level 2 叶子锁；写路径必须已持有 Level 1 `_coord_lock` |

## 2. 无死锁证明要点

1. **偏序无环性**：所有锁获取边的方向严格满足 `level(next) > level(current)`（同锁重入除外）。因为只有两个层级（Level 1 -> Level 2）且同一层级的不同叶子锁之间互相禁止嵌套，锁等待图（Wait-For Graph）在静态结构与运行时检查下均为有向无环图（DAG），不可能形成循环等待。
2. **所有权检查与锁序兼容**：`CleanupStateMachine` 在进入 Level 2 内部锁前，通过无锁线程归属查询 `self._owner_lock.is_held_by_current_thread()` 校验 Level 1 持有权，绝不反向尝试获取 `_coord_lock`，因此不会引入 `Level 2 -> Level 1` 逆序边。
3. **异常与超时安全释放**：
   - 锁获取超时（`acquire(timeout=...) -> False`）时不会将锁压入线程本地锁栈，调用方绝不调用 `release()`。
   - `OrderedRLock.release()` 在释放底层 `RLock` 前检查当前线程栈顶归属；若错误调用未持有锁的 `release()`，抛出 `RuntimeError` 且不破坏线程锁栈。

## 3. 实测验证结果

- `tests/test_lock_order_and_deadlock_r312.py`（5/5 PASS，见 `logs/deadlock_tests.log`）：
  - `test_01_lock_hierarchy_levels_and_reverse_rejection`：验证 `Level 1 -> Level 2` 合法、`Level 2 -> Level 1`（含 `CleanupStateMachine._lock`）抛 `LockOrderViolationError`、`Level 2 -> Level 2` 跨叶子嵌套抛 `LockOrderViolationError`。
  - `test_02_concurrent_worker_start_and_cleanup_no_deadlock`：并发启动/回收托管 Worker 与执行清理，零死锁、零残留锁。
  - `test_03_concurrent_stream_registration_and_cleanup_no_deadlock`：并发注册/注销托管 Stream 与执行清理，零死锁、零残留锁。
  - `test_04_concurrent_transaction_start_and_cleanup_no_deadlock`：并发开启/结束训练事务与执行清理，零死锁、零残留锁。
  - `test_05_ordered_rlock_release_without_ownership_fails_safely`：未持锁误调用 `release()` 安全抛错且锁可继续正常获取。
- 3 × 1000 次高并发压测（见 `logs/concurrency_stress.log`）：全部线程正常退出（`all_threads_exited=True`），全部锁已释放（`all_locks_released=True`），全部准入闸门恢复开启（`all_gates_unblocked=True`）。
