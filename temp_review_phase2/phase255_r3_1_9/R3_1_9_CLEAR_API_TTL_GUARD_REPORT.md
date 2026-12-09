# Phase 2.5.5-R3.1.9 真实 CUDA 清理 API 最终 TTL 授权门控报告（问题 A）

## 1. R3.1.8 原始问题与复现确认

- **原始问题**：R3.1.8 的 `safe_clear_cublas_workspaces_v3()` 仅在进入 `cleanup_critical_section()` 时校验一次 Token TTL，随后执行 `check_cuda_health()`、`synchronize_device()`、`synchronize_managed_streams()`、`transition_state_or_raise(CLEARING)`、`get_allocator_stats()` 与 `get_clear_api()`，若上述耗时操作期间 TTL 到期，程序依然会执行 `clear_fn()`。
- **复现结果**（`logs/baseline_r318_reproduction.log`）：在只读导入 R3.1.8 后，于 `synchronize_device()` 中将受控时钟推进至过期后 5 秒，实测 `clear_fn_calls=1, clear_api_invoked=True, status=PASS_NOOP_ALREADY_EMPTY`，原始问题 100% 复现。

## 2. 修改内容与最终门控精确位置

- 在 `WorkspaceClearBoundaryManager` 新增 `verify_final_clear_authorization_unlocked(token, device_str)`，校验全部 11 项不变量，严格要求 `time.monotonic() < expires_at_monotonic`（`now >= expires_at_monotonic` 即 Fail-Closed）。
- 在 `safe_clear_cublas_workspaces_v3()` 中精确放置于：
  `check_cuda_health` -> `synchronize_device` -> `synchronize_managed_streams` -> `CLEARING` 转换 -> `get_allocator_stats` -> `get_clear_api()` -> **`verify_final_clear_authorization_unlocked()`** -> `clear_fn()`。
- 最终门控与 `clear_fn()` 之间**没有任何同步操作、外部回调、锁获取或 I/O**，且整个区间由 `cleanup_critical_section()` 持续持有 Level 1 `_coord_lock` 保护，其他线程无法在此瞬间撤销或替换授权。

## 3. 到期后为何一定不会调用 `clear_fn()` 及证明

- 当 `final_auth["valid"]` 为 `False` 时，函数立即执行 `boundary_manager.abort_active_state(...)` 并通过 `_refuse("REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API", ...)` 提前返回，代码控制流永不抵达 `clear_fn()`。
- `cleanup_critical_section()` 的 `finally` 块自动消费并释放当前令牌、清空活跃字段、解封三路 `AdmissionGate`、复位状态机至 `IDLE` 并释放 Level 1 `_coord_lock`。
- **AST 结构审计证明**（`artifacts/structural_audit_r319_output.json`）：`final_clear_gate_verified=true`。
- **A1–A8 确定性测试实测结果**（`logs/01_clear_api_ttl_guard.log`，8/8 PASS）：

| 编号 | 测试用例 | 时钟推进时机 | `clear_fn` 调用次数 | 状态与后置一致性 | 结果 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| A1 | `test_a1_ttl_expires_during_device_sync_refuses_clear_fn` | `synchronize_device()` | `0` | `REFUSED_TOKEN_EXPIRED_BEFORE_CLEAR_API` / 全量清理 | PASS |
| A2 | `test_a2_ttl_expires_during_managed_stream_sync_refuses_clear_fn` | `synchronize_managed_streams()` | `0` | 流保留 / 门控解封 / `IDLE` | PASS |
| A3 | `test_a3_ttl_expires_during_allocator_stats_refuses_clear_fn` | `get_allocator_stats()` | `0` | 令牌已消费 / Capability 失效 / `IDLE` | PASS |
| A4 | `test_a4_ttl_expires_during_get_clear_api_refuses_clear_fn` | 临界区内 `get_clear_api()` | `0` | `clear_api_invoked=False` / `IDLE` | PASS |
| A5 | `test_a5_exact_boundary_now_equals_expires_at_refuses_clear_fn` | 精确边界 `now == expires_at` | `0` | Fail-Closed 拒绝 / `IDLE` | PASS |
| A6 | `test_a6_strictly_before_expiry_invokes_clear_fn_once` | 过期前 `now < expires_at` | `1` | 正常执行一次 / `IDLE` | PASS |
| A7 | `test_a7_reentry_with_expired_token_after_refusal_still_refused` | 过期拒绝后重入 | `0` | 二次调用仍拒绝 (`REFUSED_UNAUTHORIZED`) | PASS |
| A8 | `test_a8_exception_near_final_gate_recovers_cleanly` | 最终门控附近可控异常 | `0` | `REFUSED_CRITICAL_SECTION_EXCEPTION` / 全量恢复 | PASS |

## 4. 残余时间窗口诚实边界

- **API 启动前**：所有同步、探针、统计与句柄获取均位于最终门控之前，不再存在可绕过 TTL 的耗时窗口。
- **API 启动后**：一旦最终门控放行并进入底层同步 `clear_fn()`，单个不可逆同步 CUDA API 执行期间若时钟越过 `expires_at_monotonic`，**不能也不应强行中断正在执行的底层 C++/CUDA 调用**；授权线性化点明确定义为最终门控通过并启动 `clear_fn()` 的瞬间。
