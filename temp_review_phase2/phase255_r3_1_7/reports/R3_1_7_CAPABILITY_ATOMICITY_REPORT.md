# Phase 2.5.5-R3.1.7 InternalCleanupCapability 原子授权报告

## 1. R3.1.6 TOCTOU 竞态根因

在 R3.1.6 中，`ManagedStreamRegistry.unregister_stream_authorized()` 先调用 `coordinator.verify_internal_cleanup_capability()`（获取并立即释放 Level 1 `_coord_lock`），随后再单独获取 Level 2 `StreamRegistry._lock` 执行 `_streams.pop()`。在两把锁之间的无保护窗口内，并发线程调用 `revoke_active_boundary()` 可成功撤销清理边界，但原线程仍继续删除 Stream；同时 R3.1.6 未校验 `_in_critical_section`，允许临界区外直接使用 Capability。

## 2. R3.1.7 原子化锁序与线性化设计

| 锁对象 | 锁级别 | 保护状态 | 获取与释放顺序 |
|---|---|---|---|
| `WorkspaceClearBoundaryManager._coord_lock` | Level 1 (`OrderedRLock`) | `_boundary_active`、`_in_critical_section`、`_active_owner_thread_id`、`_active_token_id`、`_active_token_epoch`、`_revoked_tokens`、`_consumed_tokens`、`_atomic_unregister_active`、`CleanupStateMachine` | 最先获取、最后释放（严格 LIFO） |
| `ManagedStreamRegistry._lock` | Level 2 (`OrderedRLock`) | `_streams`、`_version`、`_admission_blocked` | 仅在持有 Level 1 `_coord_lock` 期间嵌套获取，并在释放 Level 1 前释放 |

### 原子执行路径

1. `ManagedStreamRegistry.unregister_stream_authorized(stream_id, cleanup_capability=cap)` 仅校验精确类型 `type(cap) is InternalCleanupCapability` 与绑定协调器存在，随后直接委托至 `WorkspaceClearBoundaryManager.execute_authorized_stream_unregister(cap, stream_id)`。
2. `execute_authorized_stream_unregister()` 获取并**持续持有** Level 1 `_coord_lock`，一次性执行 7 项原子校验：
   - 协调器已初始化且非 standalone 状态机；
   - `_boundary_active is True` 且 `_active_token_id is not None`；
   - **`_in_critical_section is True`**（严格限定于真实 `cleanup_critical_section` 内部）；
   - **`_active_owner_thread_id == threading.get_ident()`**（严格限定于当前临界区持有线程）；
   - `state_machine.state in (CleanupState.CRITICAL_SECTION, CleanupState.CLEARING)`；
   - `cap.token_id` 不在 `_revoked_tokens` 且不在 `_consumed_tokens`；
   - `cap.coordinator_id`、`cap.token_id`、`cap.epoch` 与 `secrets.compare_digest(cap._issuer_nonce, self._secret_nonce)` 全部匹配。
3. 校验通过后，在**不释放 Level 1 `_coord_lock`** 的前提下，置位受保护内部标志 `_atomic_unregister_active = True`，调用 `stream_registry._atomic_unregister_under_coordinator_lock(stream_id)` 获取 Level 2 `StreamRegistry._lock` 执行原子删除与版本递增（若目标不存在则返回 `False` 且不产生虚假版本递增），随后在 `finally` 中复位 `_atomic_unregister_active = False` 并释放 Level 1 锁。
4. `revoke_active_boundary()` 与 `revoke_token_if_active()` 同样在 Level 1 `_coord_lock` 上串行化，并在 `_in_critical_section is True` 时拒绝中途撕裂边界，确保撤销与内部注销**严格线性化**、零死锁、零部分提交。

## 3. 验证结果（`logs/capability_atomicity.log`）

- `tests/test_capability_atomicity.py`：**16 / 16 PASS**（覆盖临界区外拒绝、真实临界区内成功、布尔/`None`/伪造 nonce/错误 epoch/错误 token_id/错误 coordinator_id 拒绝、直接调用 `_atomic_unregister_under_coordinator_lock` 拒绝、持有 `_coord_lock` 仍拒绝、伪造内部属性拒绝等）。
- `tests/test_capability_replay.py`：**6 / 6 PASS**（覆盖临界区退出后重放、撤销后重放、旧 epoch 重放、跨协调器重放、跨线程重放、异常中止临界区后重放）。
