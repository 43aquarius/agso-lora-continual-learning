# Phase 2.5.5-R3.1.10 清理 API 最终 TTL 线性化点报告（Task D）

## 1. 端到端调用链路验证

独立核验 `safe_clear_cublas_workspaces_v3()` 执行顺序：
`CUDA health check -> synchronize_device -> synchronize_managed_streams -> transition to CLEARING -> get_allocator_stats -> get_clear_api -> verify_final_clear_authorization_unlocked (final TTL check) -> clear_fn()`。

## 2. 线性化边界语义

- **最终门控通过之前过期（`now >= expires_at_monotonic`）**：立即 fail-closed 返回 `REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API`，`clear_fn()` 调用次数严格为 `0`，`clear_api_invoked=False`，状态机安全中止并复位为 `IDLE`，全部 AdmissionGate 解封。
- **最终门控通过之后 `clear_fn()` 已启动**：允许该次同步 API 正常执行完毕，**不强行中断底层同步 CUDA/C++ API**（明确不宣称可在 C++/CUDA API 执行中途安全撤销）。

## 3. A1–A9 测试结果汇总（全部 PASS）

| 用例 | 场景 | 预期行为 | 结果 |
|---|---|---|---|
| A1 | `synchronize_device()` 期间过期 | 拒绝调用 `clear_fn()`（调用次数 0） | PASS |
| A2 | `synchronize_managed_streams()` 期间过期 | 拒绝调用 `clear_fn()`，Stream 保留 | PASS |
| A3 | `get_allocator_stats()` 期间过期 | 拒绝调用 `clear_fn()` | PASS |
| A4 | `get_clear_api()` 期间过期 | 拒绝调用 `clear_fn()` | PASS |
| A5 | 最终门控精确边界 `now == expires_at_monotonic` | fail-closed 拒绝 | PASS |
| A6 | 最终门控严格有效 `now < expires_at_monotonic` | `clear_fn()` 执行恰 1 次 | PASS |
| A7 | 过期拒绝后重放旧 Token | 再次拒绝，`clear_fn()` 仍为 0 次 | PASS |
| A8 | 最终门控附近抛出异常 | 拒绝调用 `clear_fn()`，状态完整恢复 | PASS |
| **A9（新增）** | 最终门控通过后立即启动 `clear_fn()` 且在 API 启动后推进时钟超时 | 门控到 `clear_fn()` 间 0 锁/0 阻塞；已启动的同步 API 正常完成不强行中断 | **PASS** |
