# Phase 2.5.5-R3.1.9 九类关键场景并发线性化证明

所有场景严格维持 `Level 1 BoundaryManager._coord_lock -> Level 2 StreamRegistry._lock / WorkerRegistry._lock / TransactionCoordinator._lock` 单向锁序，且 Level 2 锁后复验采用零加锁的 `_verify_internal_cleanup_capability_lockfree_under_l2()`，不引入任何 `Level 2 -> Level 2` 冲突。

| 场景 | 事件顺序 | 锁持有状态 | Token 状态 | Capability 状态 | Stream 状态 | 状态机 | 最终结果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 正常未过期 Stream 注销** | 进 CS -> 持 L1 -> 首次校验 -> 持 L2 -> L2 后无锁复验 (`now < exp`) -> `pop` -> 退 CS | L1 持续 -> L2 短暂 -> LIFO 释放 | 消费入 `_consumed_tokens` | 退出后失效 | 删除 1 次，版本 `+1` | `CRITICAL_SECTION -> CLEARING -> COMPLETED -> IDLE` | 合法单次删除 (`test_b1`, `test_b4`) |
| **2. 等待 Level 2 锁期间过期** | 进 CS -> 持 L1 -> 首次校验通过 -> 阻塞等 L2 -> 时钟推进至过期 -> 获 L2 -> L2 后无锁复验失败 (`now >= exp`) -> 抛 `StreamAdmissionError` -> 退 CS | L1 持续 -> 等 L2 -> 获 L2 后立即释放 -> 释放 L1 | 消费入 `_consumed_tokens` | 失效不可复用 | **保留未删，版本不变** | `CRITICAL_SECTION -> ABORTED -> IDLE` | Fail-Closed 拒绝 (`test_ttl_expiry_while_waiting_for_level2_stream_lock_refuses_unregister`) |
| **3. 精确到期边界 (`now == exp`)** | 入口 / L2 锁后 / `clear_fn` 最终门控任一点遇 `now == expires_at` | L1 持有（L2 视路径）-> 全释放 | 撤销或消费 | 失效 | 保留未删 / `clear_fn` 0 次 | `ABORTED -> IDLE` | Fail-Closed 拒绝 (`test_a5`, `test_b2`, `test_ttl_02`) |
| **4. 撤销优先** | 撤销线程先持 L1 完成撤销并释放 -> 清理线程获 L1 发现 `token_revoked` 拒绝进 CS | 撤销持 L1 释放 -> 清理持 L1 释放 | 记录在 `_revoked_tokens` | 失效 | **保留未删，版本不变** | `IDLE` | `Revoke < Cleanup` (`test_b1_01`) |
| **5. 清理优先** | 清理线程先进 CS 持 L1 -> 撤销线程阻塞在 L1 -> 清理完成原子注销并退出 -> 撤销获 L1 见 `IDLE` 返回 | 清理持续持 L1 (含 L2) 释放 -> 撤销获 L1 释放 | 消费入 `_consumed_tokens` | 失效 | 删除 1 次，版本 `+1` | `IDLE` | `Cleanup < Revoke` (`test_b1_02`) |
| **6. CUDA 同步期间过期** | 进 CS -> 健康检查通过 -> `synchronize_device()` / `synchronize_managed_streams()` 期间时钟过期 -> 最终门控拒绝 | L1 持续持有直至返回后 `finally` 释放 | 消费入 `_consumed_tokens` | 失效 | 保留，`clear_fn` 调用 **0 次** | `CLEARING -> ABORTED -> IDLE` | `REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API` (`test_a1`, `test_a2`) |
| **7. 实际清理 API 启动前过期** | `get_allocator_stats()` / `get_clear_api()` 期间时钟过期 -> `verify_final_clear_authorization_unlocked()` 拒绝 | L1 持续持有直至返回后 `finally` 释放 | 消费入 `_consumed_tokens` | 失效 | `clear_api_invoked=False`, `clear_fn` **0 次** | `CLEARING -> ABORTED -> IDLE` | `REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API` (`test_a3`, `test_a4`) |
| **8. 实际清理 API 启动后到期** | 最终门控通过 (`now < exp`) -> 同步 `clear_fn()` 启动 -> 执行期间时钟到达 `exp` -> `clear_fn()` 正常完成 | L1 持续持有覆盖整个 `clear_fn()` 直至退出 | 消费入 `_consumed_tokens` | 退出后失效 | `clear_fn` 完成既定 1 次执行 | `CLEARING -> COMPLETED -> IDLE` | 不强行中断已启动同步 API（线性化点为门控放行瞬间） |
| **9. 异常退出统一资源回收** | CS 内或最终门控附近抛出可控异常 -> `except` 触发 `abort` -> `finally` 消费令牌、解封三路门控、复位 `IDLE`、释放 L1 | L1 在 `finally` 必然释放，无锁泄漏 | 消费入 `_consumed_tokens` | 失效 | 流保持异常前一致状态，`clear_fn` 0 次 | `ABORTED -> IDLE` | 零状态分裂、零门控卡死 (`test_a8`, `test_b1_04`) |
