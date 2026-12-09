# Phase 2.5.5-R3.1.9 实施报告

## 1. 修改前 R3.1.8 基线复现结果（`logs/baseline_r318_reproduction.log`）

```text
=== R3.1.8 Baseline P1 Forensics & Reproduction ===
Timestamp UTC: 2026-12-09T12:57:15.554222+00:00
Target (read-only): temp_review_phase2/phase255_r3_1_8/

[P1-A REPRODUCED] R3.1.8 safe_clear_cublas_workspaces_v3 after TTL expired during synchronize_device: clear_fn_calls=1, clear_api_invoked=True, status=PASS_NOOP_ALREADY_EMPTY
[P1-B REPRODUCED] R3.1.8 execute_authorized_stream_unregister after TTL expired while waiting for Level 2 lock: deleted=True, stream_still_present=False
```

## 2. 最小化手术式代码修改（仅位于 `temp_review_phase2/phase255_r3_1_9/diagnostics/`）

1. `diagnostics/workspace_clear_authorization.py`：
   - 新增 `verify_final_clear_authorization_unlocked(token, device_str)`：在已持有 Level 1 `_coord_lock` 下核验全部 11 项条件（初始化状态、锁持有者、临界区所有权线程、活跃边界、令牌精确类型与 nonce、token_id、device_str、epoch、cleanup_tx_id、未消费/未撤销、状态机处于 `CLEARING` 且未损坏、以及严格 `time.monotonic() < _active_token_expires_at_monotonic`）。
   - 新增 `_verify_internal_cleanup_capability_lockfree_under_l2(cap)`：专为已同时持有 Level 1 `_coord_lock` 与 Level 2 `ManagedStreamRegistry._lock` 的原子流注销路径设计，**不获取任何额外锁**（尤其不访问需要 Level 2 锁的 `CleanupStateMachine._lock`），在 `pop` 前复验 7 维 Capability 绑定与严格单调时钟 TTL。
   - 更新 `execute_authorized_stream_unregister()` 将 `cleanup_capability=cap` 传给 `_atomic_unregister_under_coordinator_lock()`。
2. `diagnostics/stream_registry.py`：
   - 更新 `_atomic_unregister_under_coordinator_lock(stream_id, *, cleanup_capability=None)`：在 `with self._lock.hold():` **之内**、`self._streams.pop()` **之前**调用 `self._coordinator._verify_internal_cleanup_capability_lockfree_under_l2(cleanup_capability)`，失败立即抛出 `StreamAdmissionError`，保证 `pop` 与 `_version += 1` 均不发生。
3. `diagnostics/workspace_clear_adapter.py`：
   - 在 `safe_clear_cublas_workspaces_v3()` 中紧邻 `clear_fn()` 之前（严格位于 `check_cuda_health`、`synchronize_device`、`synchronize_managed_streams`、`CLEARING` 转换、`get_allocator_stats` 与 `get_clear_api()` 之后）插入最终授权门控；到期后调用 `abort_active_state()` 并返回 `REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API`（`clear_api_invoked=False`, `executed=False`, `succeeded=False`），由 `cleanup_critical_section()` 的 `finally` 块统一完成令牌消费、三路门控解封与状态机复位 `IDLE`。
4. `diagnostics/additional_audit_scripts.py`：
   - 新增基于 Python AST 调用行号的结构审计，客观验证 `get_clear_api < verify_final_clear_authorization_unlocked < clear_fn` 以及 `self._lock.hold < _verify_internal_cleanup_capability_lockfree_under_l2 < self._streams.pop`。

完整代码差异见 `artifacts/diff_r318_vs_r319_diagnostics.diff`。

## 3. 实施过程中捕获并修复的锁序问题

在首轮实现尝试直接于 Level 2 `StreamRegistry._lock` 内部复用 `_verify_internal_cleanup_capability_unlocked()` 时，`OrderedRLock` 立即抛出：
`LockOrderViolationError: attempted to acquire CleanupStateMachine._lock (level 2) while holding ManagedStreamRegistry._lock (level 2)`。
该实测捕获证明了 `OrderedRLock` 运行时锁序防线有效，并推动我们采用零额外加锁的 `_verify_internal_cleanup_capability_lockfree_under_l2()`（状态机在 Level 1 `_coord_lock` 持续保护下已不可能被他线程修改），彻底消除 `Level 2 -> Level 2` 死锁风险。
