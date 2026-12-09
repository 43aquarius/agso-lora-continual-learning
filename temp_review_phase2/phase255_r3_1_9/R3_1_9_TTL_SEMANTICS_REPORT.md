# Phase 2.5.5-R3.1.9 端到端 TTL 语义规范报告

## 1. 统一严格 Fail-Closed 语义（Option 2 完整闭合版）

- **唯一有效谓词**：`time.monotonic() < expires_at_monotonic`。
- **精确边界**：`time.monotonic() >= expires_at_monotonic` 在系统所有授权检查点均判定为过期并 Fail-Closed 拒绝。
- **四重授权线性化点**：
  1. **Capability 签发点**（`issue_internal_cleanup_capability`）：持有 Level 1 `_coord_lock` 检查 `now < expires_at`。
  2. **临界区入口**（`cleanup_critical_section` -> `_validate_token_unlocked`）：持有 Level 1 `_coord_lock` 检查 `now < expires_at`。
  3. **Stream 注销最终点**（`_atomic_unregister_under_coordinator_lock`）：同时持有 Level 1 `_coord_lock` 与 Level 2 `StreamRegistry._lock` 后、执行 `pop` 前检查 `now < expires_at`。
  4. **真实 CUDA 清理 API 最终点**（`safe_clear_cublas_workspaces_v3` -> `verify_final_clear_authorization_unlocked`）：全部健康检查、设备/流同步、`CLEARING` 转换、统计与句柄获取完成后、调用 `clear_fn()` 前检查 `now < expires_at`。

## 2. API 启动前与启动后的明确界限

- **API 启动之前过期**：100% 拒绝执行，`clear_api_invoked=False`，触发状态机 `ABORTED -> IDLE`、令牌消费与门控解封。
- **API 启动之后才到达过期时间**：一旦在最终线性化点通过检查并启动不可逆同步 `clear_fn()`，不得中途强行中止底层同步 API；API 正常返回或抛错后按既定状态机路径完成恢复。

## 3. 测试时钟隔离证明

全部受控时钟仅存在于 `tests/` 目录下的 `unittest.mock.patch("diagnostics.workspace_clear_authorization.time.monotonic", ...)` 中，生产代码零 `clock_override`、零 `time_provider_for_test`、零 `fake_clock`、零 `test_clock`。
