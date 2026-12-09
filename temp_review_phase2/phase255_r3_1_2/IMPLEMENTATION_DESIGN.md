# Phase 2.5.5-R3.1.2 实现设计文档

## 1. 设计原则

R3.1.2 围绕四个核心不变量进行架构加固：

1. **状态机单写者所有权（Coordinator Ownership）**：生产模式下，`CleanupStateMachine` 绑定至 `WorkspaceClearBoundaryManager._coord_lock`（Level 1）。任何状态写操作（`transition`、`transition_or_raise`、`abort`、`reset_to_idle`、`force_corrupt_state_for_test` 除外）都必须验证当前线程已持有 `_owner_lock`，否则抛出 `StateMachineOwnershipError`。
2. **失败路径零副作用（Zero-Side-Effect Refusal）**：锁获取超时（`REFUSED_LOCK_TIMEOUT`）、同线程重入（`REFUSED_REENTRANT_CLEAR`）、外来/伪造/过期 Token（`REFUSED_UNAUTHORIZED`）均属于非持有者路径，绝不允许修改共享状态机、`_in_critical_section`、`_active_token_id` 或任何准入闸门。
3. **强校验状态迁移与执行前断言（Checked Transition + Pre-Clear Assertion）**：取消关键路径上的静默布尔返回值模式，统一采用 `transition_state_or_raise(expected_from, target, reason)` 与 `assert_state_is(CleanupState.CLEARING)`；在任何非 `CLEARING` 状态下调用清理逻辑均 Fail-Closed 阻断，保证 `clear_api_call_count == 0`。
4. **调用与成功分离记账（Call vs. Success Accounting）**：严格区分 `clear_api_call_count`（清理 API 是否实际被触发）与 `clear_api_succeeded_count`（清理 API 是否无异常返回），消除 FI-15 口径歧义。

## 2. 核心模块变更明细

### 2.1 `diagnostics/cleanup_state_machine.py`
- 新增异常类型：`StateMachineOwnershipError`、`InvalidStateTransitionError`。
- `OrderedRLock` 加固：
  - 新增 `is_held_by_current_thread()` 供所有权校验使用。
  - 加固 `release()`，若当前线程未持有该锁或栈顶不匹配则抛出 `RuntimeError` 且不破坏线程本地锁栈。
- `CleanupStateMachine` 加固：
  - 构造参数新增 `owner_lock: Optional[OrderedRLock] = None` 与 `standalone_test_mode: bool = False`。
  - 生产模式强制要求提供 `owner_lock` 且写操作前执行 `_require_owner_lock()`；仅单元测试显式传入 `standalone_test_mode=True` 时允许脱离协调器独立运行。
  - 新增 `transition_or_raise(expected_from, target, reason)` 与 `assert_state_is(expected, context)`。
  - 若内部状态被外部损坏为 `UNKNOWN`、非枚举值或非法态，写/断言路径统一 Fail-Closed 抛出 `InvalidStateTransitionError`。

### 2.2 `diagnostics/workspace_clear_authorization.py`
- `WorkspaceClearBoundaryManager.__init__` 将 `CleanupStateMachine(owner_lock=self._coord_lock, standalone_test_mode=False)` 绑定至 `_coord_lock`。
- 新增受控包装方法：`transition_state_or_raise(...)`、`assert_state_is(...)`、`abort_and_reset_owned(...)`。
- 新增 `revoke_token_if_active(token, reason)`：仅当传入 `token` 与当前 `_active_token_id` 匹配时才撤销，防止外来/伪造 Token 误伤活跃边界。
- `cleanup_critical_section()` 生命周期重构：
  - 独立追踪 `acquired_lock: bool` 与 `owns_active_lifecycle: bool`。
  - `_coord_lock.acquire(timeout=to)` 返回 `False` 时，**直接抛出 `LockAcquisitionTimeoutError`**，不触碰状态机、`_in_critical_section`、Token 或闸门。
  - 检测到同线程重入（`self._in_critical_section` 为 `True`）时，**直接抛出重入拒绝异常**，不重置外层上下文。
  - 验证 Token 归属失败时，**直接抛出未授权异常**，不撤销他线程活跃 Token，不修改状态机。
  - 仅在 `owns_active_lifecycle == True` 的 `finally` 分支中执行状态机收尾（`COMPLETED -> IDLE` 或 `ABORTED -> IDLE`）、释放准入闸门与清理活跃 Token。

### 2.3 `diagnostics/workspace_clear_adapter.py`
- 进入 `cleanup_critical_section` 后，调用 `boundary_manager.transition_state_or_raise(CleanupState.CRITICAL_SECTION, CleanupState.CLEARING, reason="invoke_clear_api")` 与 `boundary_manager.assert_state_is(CleanupState.CLEARING, context="before_clear_fn")`。
- 若上述任一步骤失败，立即记录拒绝结果并返回，**绝不调用 `backend.clear_workspaces()`**（`clear_api_call_count == 0`）。
- 显式分离记录：
  - `clear_api_invoked`: 布尔值，是否在合法 `CLEARING` 状态下发起了清理 API 调用；
  - `succeeded`: 布尔值，清理 API 是否无异常完成；
  - `FakeCudaHarnessV3` 同时维护 `clear_api_call_count` 与 `clear_api_succeeded_count`（FI-15 场景下分别为 `1` 与 `0`）。

### 2.4 `diagnostics/stream_registry.py`
- 在 `inspect_all_streams_graph_capture` 与 `synchronize_managed_streams` 中引入快照前后的版本号（`version`）一致性检查；若期间检测到并发漂移，Fail-Closed 拒绝放行。
