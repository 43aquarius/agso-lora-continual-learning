# Phase 2.5.5-R3.1.8 Capability 完整生命周期与状态转换报告

## 1. 授权与 Capability 11 阶段完整生命周期

1. **令牌签发 (`acquire_authorization`)**：持有 Level 1 `_coord_lock`，检查交易/Worker/Stream 静默与可信度，关闭三路准入门控，自增 `_epoch`，生成唯一 `token_id` 与逐事务唯一的 `cleanup_tx_id`，计算 `expires_at_monotonic = now + ttl_seconds`，状态机 `IDLE -> ACQUIRING -> VALIDATING`。
2. **有效期开始**：自 `issued_at_monotonic` 起有效，严格满足 `time.monotonic() < expires_at_monotonic`。
3. **授权检查 (`_validate_token_unlocked`)**：在 Level 1 `_coord_lock` 下验证类型、coordinator、nonce、未消费、未撤销、活跃边界、device、epoch、三路 version、`cleanup_tx_id`、`expires_at_monotonic` 及严格 TTL。
4. **Capability 签发 (`issue_internal_cleanup_capability`)**：在 Level 1 `_coord_lock` 下确认活跃真实令牌未撤销/未消费/未过期，签发不可变且封装的 `InternalCleanupCapability(token_id, coordinator_id, epoch, cleanup_tx_id, expires_at_monotonic, _issuer_nonce)`。
5. **临界区进入 (`cleanup_critical_section`)**：获取并持续持有 Level 1 `_coord_lock`，执行同线程重入守卫、令牌复验、交易/Worker/Graph Capture 复验，状态机 `VALIDATING -> QUIESCING -> CRITICAL_SECTION`，置 `_in_critical_section=True` 与 `_active_owner_thread_id=get_ident()`。
6. **Capability 使用 (`unregister_stream_authorized` -> `execute_authorized_stream_unregister`)**：保持 Level 1 `_coord_lock`，调用 `_verify_internal_cleanup_capability_unlocked()` 原子验证全部 7 维绑定与 Option 2 TTL。
7. **资源注销 (`_atomic_unregister_under_coordinator_lock`)**：置 `_atomic_unregister_active=True`，在持续持有 Level 1 `_coord_lock` 下获取 Level 2 `StreamRegistry._lock` 执行流删除与版本自增，退出 `finally` 复位 `_atomic_unregister_active=False`。
8. **临界区退出**：`cleanup_critical_section` 的 `finally` 复位 `_in_critical_section=False` 与 `_active_owner_thread_id=None`。
9. **令牌消费 (`_consume_and_release_unlocked`)**：将 `token_id` 加入 `_consumed_tokens`，清空 `_boundary_active`、`_active_token_id`、`_active_token_epoch`、`_active_cleanup_tx_id`、`_active_token_expires_at_monotonic`，解封三路准入门控，状态机复位 `IDLE`，最后释放 Level 1 `_coord_lock`。
10. **授权撤销 (`revoke_active_boundary` / `revoke_token_if_active`)**：获取 Level 1 `_coord_lock`（若临界区活跃则阻塞直至临界区退出），将活跃令牌写入 `_revoked_tokens` 并清空全部活跃状态与解封门控。
11. **过期与重放拒绝**：任何过期、撤销、消费、跨事务、跨 epoch、跨 coordinator、跨线程或临界区外调用均在 Level 1 `_coord_lock` 下被 Fail-Closed 拒绝。

## 2. 真实状态转换与锁/线程/授权条件图

```text
[IDLE]
  |-- acquire_authorization() [L1:_coord_lock, any thread, tx/worker/stream quiescent]
  v
[ACQUIRING] --(block 3 admission gates, mint token + cleanup_tx_id, set expires_at)--> [VALIDATING]
  |                                                                                       |
  |-- (any check fails / abort) --> [ABORTED] --(reset_to_idle)--> [IDLE]                 |
  |                                                                                       |
  |   revoke_active_boundary() [L1:_coord_lock, _in_critical_section==False]              |
  |   <-----------------------------------------------------------------------------------+
  |                                                                                       |
  |   cleanup_critical_section() [L1:_coord_lock HELD CONTINUOUSLY, owner_tid=T_owner,    |
  |   token valid & now < expires_at & tx/worker/graph-capture clean]                     |
  |                                                                                       v
  |                                                                              [QUIESCING]
  |                                                                                       |
  |                                                                                       v
  |                                                                         [CRITICAL_SECTION]
  |                                                                         (_in_cs=True, owner=T_owner)
  |                                                                            |          |
  |    execute_authorized_stream_unregister(cap, sid)                          |          |
  |    [L1:_coord_lock HELD -> L2:StreamRegistry._lock,                        |          |
  |     T==T_owner, cap matches coord/tok/epoch/tx_id/exp/nonce,               |          |
  |     Option 2: now < expires_at]                                            v          |
  |                                                                         [CLEARING]    |
  |                                                                            |          |
  |                                                              (success)     v          | (exception / abort)
  |                                                                        [COMPLETED]    v
  |                                                                            |      [ABORTED]
  |                                                                            +----+----+
  |                                                                                 |
  |<--- finally: _in_cs=False, consume token, clear active fields, unblock gates ---+
        reset_to_idle, RELEASE L1:_coord_lock
```

## 3. Capability 7 维绑定完整性核查

| 绑定维度 | 字段与校验位置 | 防御目标 |
| :--- | :--- | :--- |
| 唯一 coordinator | `cap.coordinator_id == self.coordinator_id` | 跨 coordinator 重放 (ATK-07, B2-04) |
| 当前 token | `cap.token_id == self._active_token_id` + 未消费/未撤销 | 旧 token / 伪造 token (ATK-06, ATK-09, ATK-10) |
| 当前 epoch | `cap.epoch == self._active_token_epoch` | 跨 epoch 重放 (ATK-05) |
| 唯一 issuer nonce | `secrets.compare_digest(cap._issuer_nonce, self._secret_nonce)` | 伪造 Capability (ATK-03, ATK-04) |
| 当前清理事务 | `cap.cleanup_tx_id == self._active_cleanup_tx_id` | 跨事务复用 (ATK-12, TTL-08) |
| 当前临界区与有效期 | `_in_critical_section`, 状态机处于 `CRITICAL_SECTION`/`CLEARING`, `now < _active_token_expires_at_monotonic` | 临界区外调用与 TTL 过期后执行 (ATK-01, ATK-02, ATK-11, TTL-04) |
| 当前线程 | `_active_owner_thread_id == threading.get_ident()` | 跨线程重放与并发双重注销 (ATK-08, ATK-13) |
