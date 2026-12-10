# Phase 2.5.5-R3.1.10 Level 2 底层锁竞争确定性证明（Task B）

## 1. 问题回顾与修复设计

R3.1.9 的 `_signaling_hold` 在调用原始 `sr._lock.hold()` 之前触发事件信号，只能证明“即将进入锁获取”，无法证明清理线程在真实底层互斥锁上已发生竞争。

R3.1.10 在 `tests/test_stream_lock_ttl_race.py` 中实现测试专用底层锁代理 `_ContentionObservingRLockProxy`（临时替换 `sr._lock._lock` 并在 `finally` 恢复，零生产代码修改）：

1. 持锁线程通过真实 `sr._lock.hold()` 持有底层 `threading.RLock`。
2. 清理线程进入真实 `cleanup_critical_section()`（持有 Level 1 `_coord_lock`）并调用 `sr.unregister_stream_authorized()`。
3. 清理线程进入真实 `OrderedRLock.acquire()`（先执行真实锁序检查，再调用底层 `_lock.acquire()`）。
4. 代理对清理线程先执行真实非阻塞探测 `self._real_lock.acquire(blocking=False)`；**仅当返回 `False` 时**记录 `CLEANUP_NONBLOCKING_L2_PROBE_FAILED` 与 `CONTENDED_LOCK_CONFIRMED` 并触发 `contended_lock_confirmed` 事件，随后立即调用真实阻塞 `self._real_lock.acquire(blocking=True)`。
5. 持锁线程收到 `contended_lock_confirmed` 后推进测试时钟至 TTL 过期时间并释放底层锁，清理线程随即在阻塞调用中获得真实 Level 2 锁。
6. 生产函数 `_verify_internal_cleanup_capability_lockfree_under_l2()` 在 Level 2 锁内复验 `now >= expires_at_monotonic` 失败并抛出 `StreamAdmissionError`，拒绝删除 Stream。

## 2. 真实捕获的 10 步事件因果序列（`artifacts/LOCK_CONTENTION_TRACE.json`）

初始时间 `1000.0`，TTL `5.0`（到期时间 `1005.0`），确认锁竞争后时钟推进至 `1008.0`：

| 序号 | 事件名 | 线程 ID | 线程名 |
|---:|---|---|---|
| 1 | `CLEANUP_ENTERED_LEVEL1` | `134955784372928` | `MainThread` |
| 2 | `L2_LOCK_ACQUIRED_BY_HOLDER` | `134955768850112` | `l2_holder_s_trace_expired` |
| 3 | `CLEANUP_NONBLOCKING_L2_PROBE_FAILED` | `134955784372928` | `MainThread` |
| 4 | `CONTENDED_LOCK_CONFIRMED` | `134955784372928` | `MainThread` |
| 5 | `CLOCK_ADVANCED_TO_EXPIRY` | `134955768850112` | `l2_holder_s_trace_expired` |
| 6 | `L2_LOCK_RELEASED_BY_HOLDER` | `134955768850112` | `l2_holder_s_trace_expired` |
| 7 | `CLEANUP_ACQUIRED_LEVEL2` | `134955784372928` | `MainThread` |
| 8 | `POST_L2_TTL_RECHECK_FAILED` | `134955784372928` | `MainThread` |
| 9 | `STREAM_REMAINS_PRESENT` | `134955784372928` | `MainThread` |
| 10 | `CLEANUP_FINISHED` | `134955784372928` | `MainThread` |

两个关键线程 ID 明确不同（清理线程 `134955784372928` vs 持锁线程 `134955768850112`），且 `CLOCK_ADVANCED_TO_EXPIRY`（seq=5）严格发生在 `CLEANUP_NONBLOCKING_L2_PROBE_FAILED`（seq=3）与 `CONTENDED_LOCK_CONFIRMED`（seq=4）之后、`CLEANUP_ACQUIRED_LEVEL2`（seq=7）之前。

## 3. 完整 13 项后置状态断言

| 检查项 | 预期 | 实测结果 |
|---|---|---|
| Stream 存在性 | 保留 | PASS（`s_l2_expired_main in sr._streams`） |
| Stream 版本号 | 不变 | PASS（`sr.version == v0`） |
| Token | 已消费或正确失效 | PASS（`tok.token_id in bm._consumed_tokens`） |
| Capability | 不可再次使用 | PASS（`verify_internal_cleanup_capability(cap) == False`，重用抛 `StreamAdmissionError`） |
| Boundary | 已释放 | PASS（`_boundary_active == False`） |
| AdmissionGate | 全部恢复 | PASS（tx/worker/stream 全部解除阻断） |
| 状态机 | `IDLE` | PASS（`state_machine.state == CleanupState.IDLE`） |
| Level 1 锁 | 已释放 | PASS（`_coord_lock.is_held_by_current_thread() == False`） |
| Level 2 锁 | 已释放 | PASS（`sr._lock.is_held_by_current_thread() == False`） |
| 当前线程锁栈 | 空 | PASS（`held_lock_stack_snapshot() == []`） |
| 活跃线程数 | 恢复到测试前 | PASS（`threading.active_count() == threads_before`） |
| 孤儿线程 | 0 | PASS（`0`） |
| 死锁 | 0 | PASS（`0`，全部在超时内完成） |

## 4. 全覆盖用例清单（7/7 PASS + `suite_10` 20/20 PASS）

- `test_ttl_expiry_while_waiting_for_level2_stream_lock_refuses_unregister`（等待期间过期）
- `test_b1_level2_lock_wait_does_not_expire_allows_unregister`（等待期间未过期）
- `test_b2_exact_boundary_upon_acquiring_level2_lock_refuses_unregister`（锁释放后恰好到期 `now == expires_at`）
- `test_b3_already_expired_upon_acquiring_level2_lock_refuses_unregister`（锁释放后已远超到期）
- `test_b4_uncontended_normal_unregister_deletes_once_and_bumps_version_once`（无竞争正常注销）
- `test_b5_two_threads_racing_same_capability_single_authorized_outcome`（双线程争抢同一 Capability）
- `test_b6_proxy_preserves_ordered_rlock_order_violation_check`（验证测试代理不破坏 `OrderedRLock` 锁序检查）
