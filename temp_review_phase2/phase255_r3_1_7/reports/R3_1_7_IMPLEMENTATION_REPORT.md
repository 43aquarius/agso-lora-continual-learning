# Phase 2.5.5-R3.1.7 实现报告

## 1. 基线问题复现（只读针对 R3.1.6）

在改动任何代码前，针对 `phase255_r3_1_6/diagnostics/` 执行只读复现脚本，原始结果留存于 `logs/baseline_r316_reproduction.log`：

1. **生产测试钩子复现**：`ManagedWorkerRegistry.join_worker(join_fn_override=...)`、`safe_clear_cublas_workspaces_v3(pre_critical_section_hook=..., inside_critical_section_hook=...)` 与 `run_guarded_worker_and_clear_v3(join_fn_override=...)` 均存在于 R3.1.6 生产签名中并被成功执行。
2. **扫描器漏报复现**：R3.1.6 扫描器对自身目录报告 `forbidden_interface_findings_count: 0`，未能识别 `_override` 与 `_hook` 后缀。
3. **Capability TOCTOU 与临界区外执行复现**：在 R3.1.6 中，未进入 `cleanup_critical_section` 即可直接通过 `unregister_stream_authorized()` 删除 Stream；且在 `verify_internal_cleanup_capability()` 返回并释放 `_coord_lock` 后、获取 `StreamRegistry._lock` 前触发 `revoke_active_boundary()`，Stream 仍被越权删除（`toctou_deleted_stream_after_revocation_in_r316: true`）。

## 2. R3.1.7 核心实现改动

### 2.1 彻底移除生产测试钩子（任务 A）

- **`diagnostics/worker_registry.py`**（`artifacts/r316_vs_r317_worker_registry.diff`）：删除 `join_worker()` 的 `join_fn_override` 参数与分支，无条件执行真实 `thread_obj.join(timeout=float(timeout))`。
- **`diagnostics/workspace_clear_adapter.py`**（`artifacts/r316_vs_r317_workspace_clear_adapter.diff`）：删除 `safe_clear_cublas_workspaces_v3()` 的 `pre_critical_section_hook` 与 `inside_critical_section_hook` 参数及全部钩子执行逻辑；删除 `run_guarded_worker_and_clear_v3()` 的 `join_fn_override` 参数与透传。
- **测试夹具迁移**：在 `tests/_helpers.py` 中实现 `SynchronizedTestBackend`，通过包装 `synchronize_device` 与 `get_clear_api` 使用 `threading.Event` 在测试边界外构造确定性临界区停留与异常注入，彻底替代 `inside_critical_section_hook`。

### 2.2 重写 AST 深度扫描器（任务 B）

- **`diagnostics/production_test_interface_inventory.py`**（`artifacts/r316_vs_r317_production_test_interface_inventory.diff`）：新增 14 组前后缀高危命名正则及结构化 AST 分析（外部 Callable 参数与调用追踪、局部别名传递、`**kwargs` 夹带、动态 `setattr`、敏感状态直接赋值），并建立带 `owner`/`scope`/`reason` 的透明合法业务回调白名单。
- **`diagnostics/additional_audit_scripts.py`**：补充 6 类封闭性、签名禁用参数以及 `unregister_stream_authorized` 原子委托结构的程序化复核。

### 2.3 修复 `InternalCleanupCapability` TOCTOU 竞态与临界区强制约束（任务 C）

- **`diagnostics/workspace_clear_authorization.py`**（`artifacts/r316_vs_r317_workspace_clear_authorization.diff`）：
  - 在 `WorkspaceClearBoundaryManager` 中新增 `_active_owner_thread_id` 与 `_atomic_unregister_active`，并将 `_boundary_active`、`_in_critical_section`、`_active_owner_thread_id`、`_atomic_unregister_active` 全部纳入 `_PROTECTED_ATTRS`，禁止外部 `setattr`/`delattr` 伪造。
  - 在 `cleanup_critical_section()` 进入/退出时同步维护 `_active_owner_thread_id`。
  - 新增 `execute_authorized_stream_unregister(cap, stream_id)`：在持续持有 Level 1 `_coord_lock` 下一次性校验初始化状态、精确 Capability 类型、活动边界、`_in_critical_section is True`、当前线程等于 `_active_owner_thread_id`、状态机处于 `CRITICAL_SECTION`/`CLEARING`、令牌未撤销且未消费、`coordinator_id`/`token_id`/`epoch`/`nonce` 全匹配，随后在不释放 Level 1 锁的情况下置位 `_atomic_unregister_active` 并调用 `stream_registry._atomic_unregister_under_coordinator_lock(stream_id)` 获取 Level 2 `StreamRegistry._lock` 执行删除与版本递增，最后在 `finally` 中复位标志并释放 Level 1 锁。
- **`diagnostics/stream_registry.py`**（`artifacts/r316_vs_r317_stream_registry.diff`）：
  - `unregister_stream_authorized()` 移除分离的 `verify()` + `with self._lock.hold()`，直接原子委托至 `self._coordinator.execute_authorized_stream_unregister()`。
  - `_atomic_unregister_under_coordinator_lock()` 仅在协调器 `_is_authorized_atomic_unregister_in_progress()` 为真时允许执行，防止直接调用或仅持锁越权删除。
