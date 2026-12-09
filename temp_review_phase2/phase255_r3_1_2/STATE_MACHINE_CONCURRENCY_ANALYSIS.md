# Phase 2.5.5-R3.1.2 状态机并发隔离分析

## 1. 合法状态图与所有权约束

R3.1.2 的 `CleanupStateMachine` 维持以下确定性状态集合：

`IDLE -> VALIDATING -> CRITICAL_SECTION -> CLEARING -> COMPLETED -> IDLE`
异常终止边：`VALIDATING | CRITICAL_SECTION | CLEARING -> ABORTED -> IDLE`

所有写操作（`transition`、`transition_or_raise`、`abort`、`reset_to_idle`）均受双重门禁保护：

1. **所有权门禁（Level 1）**：生产模式下必须由当前线程持有 `WorkspaceClearBoundaryManager._coord_lock`，否则在获取 `CleanupStateMachine._lock` 之前即抛出 `StateMachineOwnershipError`。
2. **叶子互斥门禁（Level 2）**：`CleanupStateMachine._lock` 保护只读快照（`state`、`history`、`illegal_transition_count`）与受控写操作之间的内存可见性，且禁止与其它 Level 2 叶子锁嵌套。

## 2. 并发竞争场景逐项分析

### 场景 A：线程 A 处于 `CRITICAL_SECTION` / `CLEARING`，线程 B 锁超时
- **R3.1.1 故障行为**：线程 B 在 `_coord_lock.acquire(timeout=to)` 返回 `False` 后直接调用 `abort()` 与 `reset_to_idle()`，将线程 A 的共享状态机打回 `IDLE`，随后线程 A 触发 `illegal_transition:IDLE->CLEARING` 并仍执行 `clear_fn()`。
- **R3.1.2 隔离机制**：线程 B 在获取 `_coord_lock` 失败后立即抛出 `LockAcquisitionTimeoutError`，`acquired_lock=False` 且 `owns_active_lifecycle=False`，`finally` 块不执行任何状态机或闸门修改。线程 A 的状态严格保持 `CRITICAL_SECTION -> CLEARING -> COMPLETED -> IDLE`。
- **实测验证**：`test_state_machine_lock_timeout_isolation.py`、FI-19/20/21/27 以及 Group 3 并发压测（1000 次 Owner 清理与 3,930 次真实 `REFUSED_LOCK_TIMEOUT` 竞争，`illegal_transitions=0`）。

### 场景 B：未持 `_coord_lock` 的外部代码直接篡改状态机
- **R3.1.2 隔离机制**：任何未持有 `_coord_lock` 的线程调用 `transition`、`transition_or_raise`、`abort`、`reset_to_idle` 均触发 `StateMachineOwnershipError`，共享状态与转换历史保持原值不变。
- **实测验证**：`test_state_machine_coordinator_ownership.py`、FI-26 及 Group 2 并发压测（1000 次并发未授权干扰全部被阻断，`unauthorized_sm_blocked=1000`）。

### 场景 C：同线程重入 `safe_clear_cublas_workspaces_v3`
- **R3.1.2 隔离机制**：内层调用因 `_coord_lock` 为可重入锁而进入协调器，立即检测到 `self._in_critical_section == True`，此时内层 `owns_active_lifecycle=False`，直接拒绝并返回 `REFUSED_REENTRANT_CLEAR`；内层退出不改变 `_in_critical_section`、状态机或准入闸门，外层正常完成清理。
- **实测验证**：`test_concurrent_cleanup_state_isolation.py::test_reentrant_clear_inside_critical_section_preserves_outer_state` 与 FI-25。

### 场景 D：外来/伪造/过期 Token 并发攻击
- **R3.1.2 隔离机制**：线程 B 携带伪造或过期 Token 调用时，即使在线程 A 处于 `VALIDATING` 间隙获取了 `_coord_lock`，`revoke_token_if_active()` 仅在 `token` 匹配当前活跃 Token 时生效，且 `cleanup_critical_section` 在未通过归属校验前不会将 `owns_active_lifecycle` 置为 `True`。线程 A 的有效 Token、状态机与准入闸门均不受破坏。
- **实测验证**：`test_concurrent_cleanup_state_isolation.py::test_forged_token_cannot_sabotage_other_threads_valid_boundary`。

### 场景 E：异常/损坏状态下的执行前阻断
- **R3.1.2 隔离机制**：即使通过测试专用钩子将状态机强行注入为 `IDLE`、`VALIDATING`、`ABORTED`、`COMPLETED`、`UNKNOWN` 或非法对象，适配器在调用 `clear_fn()` 前执行 `transition_state_or_raise(CRITICAL_SECTION, CLEARING)` 与 `assert_state_is(CLEARING)`，立即触发 `InvalidStateTransitionError` 并 Fail-Closed 阻断，实测 `clear_api_call_count == 0`。
- **实测验证**：`test_invalid_state_transition_blocks_clear.py` 与 FI-22/23/24。
