# Phase 2.5.5-R3.1.8 撤销与注销并发线性化证明

## 1. 全局锁序不变量

系统所有并发路径严格遵守 `OrderedRLock` 强制执行的两级锁序：

`Level 1: WorkspaceClearBoundaryManager._coord_lock  -->  Level 2: ManagedStreamRegistry._lock / ManagedWorkerRegistry._lock / TransactionCoordinator._lock`

- **禁止反向获取**：`OrderedRLock` 在线程本地栈上实时检测，任意尝试在持有 Level 2 锁时获取 Level 1 锁的操作立即抛出 `LockOrderViolationError`（见 `test_e15_e16_lock_acquisition_and_release_order_violations`）。
- **禁止乱序释放**：必须按 LIFO 顺序先释放 Level 2 再释放 Level 1，否则抛出 `LockReleaseOrderError`。
- **禁止释放 Level 1 后继续执行授权流修改**：`ManagedStreamRegistry.unregister_stream_authorized()` 直接委托至 `WorkspaceClearBoundaryManager.execute_authorized_stream_unregister()`，后者在单次 `with self._coord_lock.hold()` 作用域内连续完成 `_verify_internal_cleanup_capability_unlocked()` 与 `_atomic_unregister_under_coordinator_lock()`（获取 Level 2 并删除流）。

## 2. 四种核心竞争场景的逐步骤线性化表

### 场景一：撤销优先线性化（`test_b1_01`）
| 阶段 | 线程 A（撤销者） | 线程 B（清理/注销者） | Level 1 锁 | Level 2 锁 | Capability / Token | Stream 存在 | 状态机 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| T1 | 获取 `_coord_lock` 并暂停 | 尝试进入 `cleanup_critical_section()`，阻塞在 `_coord_lock` | 线程 A 持有 | 未持有 | 活跃有效 | 是 | `VALIDATING` |
| T2 | 执行 `revoke_active_boundary()`，记录 `_revoked_tokens`，清空活跃字段，解封门控，复位 `IDLE`，释放 `_coord_lock` | 仍阻塞直至 T2 结束 | 释放 | 临时获取解封后释放 | 已撤销 | 是 | `IDLE` |
| T3 | 已退出 | 获取 `_coord_lock`，`_validate_token_unlocked` 检测到 `token_revoked`，抛出 `CriticalSectionRefusedError`，释放 `_coord_lock` | 线程 B 获取后释放 | 未持有 | 无效 | **是** | `IDLE` |
- **线性化顺序**：`Revoke < CleanupAttempt`（清理失败，流完整保留）。

### 场景二：清理优先线性化（`test_b1_02`）
| 阶段 | 线程 A（清理/注销者） | 线程 B（撤销者） | Level 1 锁 | Level 2 锁 | Capability / Token | Stream 存在 | 状态机 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| T1 | 进入 `cleanup_critical_section()`，校验通过，置 `_in_cs=True` | 尝试 `revoke_active_boundary()`，阻塞在 `_coord_lock` | 线程 A 持续持有 | 未持有 | 活跃有效 | 是 | `CRITICAL_SECTION` |
| T2 | 执行 `execute_authorized_stream_unregister()`：验证 7 维绑定 + Option 2 TTL，获取 Level 2 删除流并自增版本，释放 Level 2 | 仍阻塞在 `_coord_lock` | 线程 A 持续持有 | 线程 A 短暂获取后释放 | 活跃有效 | **否** | `CRITICAL_SECTION` -> `CLEARING` -> `COMPLETED` |
| T3 | 退出临界区 `finally`：消费令牌、清空活跃字段、解封门控、复位 `IDLE`、释放 `_coord_lock` | 唤醒并获取 `_coord_lock`，看到 `_boundary_active=False` 且状态为 `IDLE`，安全返回 | 线程 B 获取后释放 | 临时解封后释放 | 已消费失效 | **否** | `IDLE` |
- **线性化顺序**：`CleanupAndUnregister < Revoke`（流被合法原子删除，后续重放均被拒绝）。

### 场景三：同步 Barrier 双向竞争（`test_b1_03`）
- 两个线程在 `threading.Barrier(2)` 同时释放并竞争唯一互斥点 Level 1 `_coord_lock`。
- 因为 `_coord_lock` 提供全序互斥，系统状态只可能落入场景一（`Revoke < Cleanup`，流保留、版本号不变、令牌在 `_revoked_tokens`）或场景二（`Cleanup < Revoke`，流删除一次、版本号 `+1`、令牌在 `_consumed_tokens`）。实测 14 组试验（12 Barrier + 2 确定性强制双序）均严格满足二选一不变量。

### 场景四：临界区异常退出与撤销竞争（`test_b1_04`）
- 清理线程进入真实临界区后在确定同步点抛出 `RuntimeError`，撤销线程同时阻塞在 `_coord_lock`。
- 清理线程在释放 `_coord_lock` 前于 `except/finally` 中完成状态机 `ABORTED -> IDLE`、令牌消费与边界释放；撤销线程随后获取 `_coord_lock` 看到干净的 `IDLE` 状态。无状态分裂、无未消费令牌、无流误删。
