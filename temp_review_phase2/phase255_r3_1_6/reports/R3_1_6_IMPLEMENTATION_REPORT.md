# Phase 2.5.5-R3.1.6 实现报告（生产测试注入接口清除与准入边界封闭）

## 1. 阶段目标与安全原则

Phase 2.5.5-R3.1.6 在严格隔离目录 `temp_review_phase2/phase255_r3_1_6/` 内完成全生产组件测试注入接口清除、准入绕过参数移除以及跨组件安全边界加固。本阶段严格遵循以下安全原则：

1. **生产对象不知晓测试注入接口**：全部生产组件（`ManagedWorkerRegistry`、`ManagedStreamRegistry`、`TransactionCoordinator`、`CleanupStateMachine`、`WorkspaceClearBoundaryManager`）不再暴露任何测试注入方法或布尔准入绕过参数，且不以改名私有方法的方式保留后门。
2. **持锁不等于业务授权**：持有 `WorkspaceClearBoundaryManager._coord_lock` 仅表示获得同步互斥权限，不授予任何状态注入、历史篡改或准入绕过能力。
3. **合法内部清理以不可伪造 Capability 授权**：在 AdmissionGate 关闭期间，普通调用者不得注册、替换或注销 Stream；合法清理事务则通过活动 `WorkspaceClearBoundaryManager` 签发的 `InternalCleanupCapability` 执行 `unregister_stream_authorized()`，令牌撤销或事务结束后 Capability 立即失效。
4. **CPU-only 隔离范围**：全部验证在无 GPU 环境下使用固定随机种子 `20261208` 执行，不涉及真实 CUDA 认证或 M1–M5 正式实验。

## 2. 核心代码变更清单

### 2.1 `diagnostics/worker_registry.py`（Diff：`artifacts/r315_vs_r316_worker_registry.diff`）

- 移除 4 个公开测试注入/强制注销方法：`inject_unknown_state()`、`inject_inconsistent_state()`、`inject_missing_exception_info()`、`force_unregister_worker_unsafe()`。
- 通过 `__init_subclass__` 封闭类继承，防止测试子类混入生产路径。
- 通过 `__setattr__` 与 `__delattr__` 保护核心内部属性（`_lock`、`_coordinator`、`_workers`、`_state_trusted`、`_admission_blocked`、`_block_reason`、`_version`、`_initialized`）。
- 完整保留正常生产生命周期能力：`start_managed_worker()`、`join_worker()`、`inspect_state()`、`block_new_workers()`、`unblock_new_workers()` 及异常信息记录。

### 2.2 `diagnostics/stream_registry.py`（Diff：`artifacts/r315_vs_r316_stream_registry.diff`）

- 从全部 5 个变更方法中彻底移除 `bypass_admission_for_test` 参数：`register_stream`、`replace_stream`、`unregister_stream`、`update_stream_capture_probe`、`set_unmanaged_external_streams_possible`。
- 新增封闭冻结数据类 `InternalCleanupCapability(token_id, coordinator_id, epoch, _issuer_nonce)` 与受限内部清理入口 `unregister_stream_authorized(stream_id, *, cleanup_capability)`。该方法必须回调绑定协调器的 `verify_internal_cleanup_capability(cleanup_capability)` 校验活动边界、协调器身份、epoch 与一次性随机 nonce，拒绝任何布尔参数或外部构造的伪造 Capability。
- 封闭 `ManagedStreamRegistry` 与 `InternalCleanupCapability` 子类继承，并保护全部核心内部属性（`_streams`、`_admission_blocked`、`_registry_trusted`、`_registry_available`、`_unmanaged_external_streams_possible`、`_version` 等）。

### 2.3 `diagnostics/workspace_clear_authorization.py`（Diff：`artifacts/r315_vs_r316_workspace_clear_authorization.diff`）

- **`TransactionCoordinator`**：移除 `inject_unknown_state()`、`inject_inspect_exception()` 与 `begin_transaction(bypass_admission_for_test=...)`；封闭子类继承；保护核心内部属性；新增原子不可变事务历史元组 `_history` 与只读 `history()` 方法，记录每次合法 `begin`/`end` 迁移。
- **`WorkspaceClearBoundaryManager`**：
  - 构造函数强制执行精确类型校验（`type(worker_registry) is ManagedWorkerRegistry`、`type(stream_registry) is ManagedStreamRegistry`、`type(tx_coordinator) is TransactionCoordinator`），拒绝任何 duck-typing 测试替身或子类。
  - 将 `worker_registry`、`stream_registry`、`tx_coordinator`、`_secret_nonce`、`coordinator_id` 纳入 `_PROTECTED_ATTRS`，禁止运行期替换或删除。
  - 新增 `issue_internal_cleanup_capability(token)` 与 `verify_internal_cleanup_capability(cap)`，将内部清理权限严格绑定到当前活动边界、真实令牌 ID、epoch、协调器身份与高熵 nonce。

### 2.4 `diagnostics/cleanup_state_machine.py`（Diff：`artifacts/r315_vs_r316_cleanup_state_machine.diff`）

- 100% 保留 R3.1.5 全部安全机制（唯一受控写入、不可变历史元组、严格 owner lock 校验、无 `inject_state_for_test`、属性写删拦截、fail-closed 迁移）。
- 将内部 `_mark_corrupted_internal` 逻辑内联至受控迁移路径，使全生产目录 AST 静态扫描的禁用/高危模式计数归零（`0`）。

### 2.5 `diagnostics/workspace_clear_adapter.py` 与 `diagnostics/__init__.py`

- 保持与 R3.1.5 逐字节一致，确认适配层无需依赖任何被移除的测试钩子即可完成全部合法清理流程。

## 3. 测试替身与生产对象隔离方案

所有测试专用故障替身（`FaultyWorkerRegistryDouble`、`FaultyStreamRegistryDouble`、`FaultyTransactionCoordinatorDouble`、`DuckTypedManagerDouble`）均独立放置在 `tests/_helpers.py` 中，不继承生产类、不注入生产构造路径，并通过 `tests/test_test_fixture_production_isolation.py` 验证生产 `WorkspaceClearBoundaryManager` 在构造期与运行期均严格拒绝此类替身。
