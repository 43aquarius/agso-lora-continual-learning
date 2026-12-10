# Phase 2.5.5-R3.1.11 Level 2 Stream 锁竞争回归报告

独立复核 `tests/test_stream_lock_ttl_race.py`（7/7 PASS）与 `tests/run_concurrency_stress_r3111.py` `suite_10`（20/20 PASS）：

- 持锁线程真实持有 `sr._lock._lock` 底层 `threading.RLock`，清理线程进入真实 `OrderedRLock.acquire()` 并在代理中执行真实非阻塞探测 `real_lock.acquire(blocking=False)` 返回 `False` 后才触发 `CONTENDED_LOCK_CONFIRMED` 与时钟推进，随后进入真实阻塞获取。
- 取得 Level 2 锁后，`_verify_internal_cleanup_capability_lockfree_under_l2()` 拒绝过期删除，Stream 保留、版本号不变、Token/Capability 失效、全部锁与锁栈清空、线程退出、代理在 `finally` 恢复原始锁。
- 完整 10 步事件轨迹已重新捕获并保存至 `artifacts/LOCK_CONTENTION_TRACE.json`（过期场景 10 步事件，有效场景 8 步事件）。
