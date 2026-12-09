# Phase 2.5.5-R3.1.9 Level 2 Stream 锁等待期间 TTL 过期竞态报告（问题 B）

## 1. R3.1.8 过期窗口与复现确认

- **原始窗口**：R3.1.8 中 `execute_authorized_stream_unregister()` 在获取 Level 1 `_coord_lock` 后验证 Capability 与 TTL，随后进入 `_atomic_unregister_under_coordinator_lock()` 并等待获取 Level 2 `ManagedStreamRegistry._lock`。若在等待 Level 2 锁期间 TTL 到期，获取锁后直接执行 `self._streams.pop()`，导致过期授权仍删除流。
- **复现结果**（`logs/baseline_r318_reproduction.log`）：在等待 Level 2 锁窗口推进时钟至过期后 5 秒，R3.1.8 实测返回 `deleted=True, stream_still_present=False`，问题 100% 复现。

## 2. 修复后的锁获取与验证顺序

严格保持 `Level 1 BoundaryManager._coord_lock -> Level 2 ManagedStreamRegistry._lock`：
1. 获取 Level 1 `_coord_lock`。
2. 校验完整 Capability（含状态机状态与首次 TTL 校验）。
3. 置 `_atomic_unregister_active = True`，进入 `ManagedStreamRegistry._atomic_unregister_under_coordinator_lock(stream_id, cleanup_capability=cap)`。
4. 获取 Level 2 `ManagedStreamRegistry._lock`（此时 Level 1 仍持续持有）。
5. **在 `self._streams.pop()` 之前**，调用零加锁的 `_verify_internal_cleanup_capability_lockfree_under_l2(cap)` 再次校验 7 维绑定及 `time.monotonic() < expires_at_monotonic`。
6. 若复验失败，立即抛出 `StreamAdmissionError`，不执行 `pop`、不递增 `_version`；仅当复验通过才删除流并使 `_version += 1`。
7. `finally` 复位 `_atomic_unregister_active = False`，按严格 LIFO 顺序释放 Level 2 再释放 Level 1。

## 3. 为什么没有死锁与无锁复验设计

- Level 1 `_coord_lock` 与 Level 2 `ManagedStreamRegistry._lock` 始终单向获取，从未反向获取。
- `_verify_internal_cleanup_capability_lockfree_under_l2()` **不获取任何锁**（不访问需要 Level 2 锁的 `CleanupStateMachine._lock`），彻底杜绝 `Level 2 -> Level 2` 锁序冲突。由于 Level 1 `_coord_lock` 持续被当前线程持有，其他线程无法修改状态机或边界状态，因此锁后无锁复验既安全又无死锁风险。

## 4. 锁等待期间推进时钟的确定性测试实测（`logs/02_stream_lock_ttl_race.log`，6/6 PASS）

测试中由独立线程 `_l2_holder` 真实持有 `sr._lock`，通过 `threading.Event` 确定性等待清理线程进入 `sr._lock.hold()` 竞争点，在持有 Level 2 锁的同时推进受控时钟，再释放 Level 2 锁（零 `time.sleep()` 猜测）：

| 测试用例 | 锁等待期间时钟 | 预期与实测 | 12 项后置状态核查 |
| :--- | :--- | :--- | :---: |
| `test_ttl_expiry_while_waiting_for_level2_stream_lock_refuses_unregister` | 推进至过期 (+3s) | 抛出 `StreamAdmissionError`，流保留，版本不变 | 12/12 全通过 |
| `test_b1_level2_lock_wait_does_not_expire_allows_unregister` | 仍有效 (`now < exp`) | 成功删除一次，版本 `+1` | 12/12 全通过 |
| `test_b2_exact_boundary_upon_acquiring_level2_lock_refuses_unregister` | 精确边界 (`now == exp`) | 拒绝删除，流保留，版本不变 | 12/12 全通过 |
| `test_b3_already_expired_upon_acquiring_level2_lock_refuses_unregister` | 远超过期 (+995s) | 拒绝删除，流保留，版本不变 | 12/12 全通过 |
| `test_b4_uncontended_normal_unregister_deletes_once_and_bumps_version_once` | 无竞争正常路径 | 首次 `True` 版本 `+1`，二次 `False` 版本不变 | 12/12 全通过 |
| `test_b5_two_threads_racing_same_capability_single_authorized_outcome` | 双线程争抢同一 Cap | 仅拥有者成功 1 次，他线程拒绝，版本 `+1` | 12/12 全通过 |

## 5. 是否还存在其他未覆盖窗口

在获取 Level 2 `StreamRegistry._lock` 之后到 `self._streams.pop()` 之间仅有一条内存级 Python 字典 `pop` 与整数自增，无任何锁等待、同步或外部回调，因此 Stream 注销路径的锁等待过期窗口已完全闭合。
