# Phase 2.5.5-R3.1 独立代码重审报告（R3_1_REAUDIT）

## 1. 审计基线

- **审计目标提交**：`cfdea6c359f1924829a26b1558d5ee66ff70e4c5`（分支 `review/phase-2-2-temp`，父提交 `76b5a9d9ad550cc73fe07b158932af4173fd6560`）
- **审计文件范围**：`temp_review_phase2/phase255_r3_1/diagnostics/` 全部 5 个模块、`tests/` 全部测试、`TEST_RESULTS.json` 及 `logs/` 全部原始日志。
- **总结论**：独立审查提出的全部四项问题（问题 A、B、C、D）在 R3.1 源码中**均真实存在**，必须在本阶段（R3.1.1）通过统一锁顺序、原子清理临界区、完整 Stream 生命周期纳入边界以及异常 Worker 严格阻断彻底修复，并给出修复前后对比测试证据。

## 2. 问题 A：Stream 注册表未纳入清理授权边界的状态变更管理（确认存在）

- **精确文件路径与行号**：
  - `temp_review_phase2/phase255_r3_1/diagnostics/stream_registry.py`：`ManagedStreamRegistry.__init__()` 第 95 行（默认 `unmanaged_external_streams_possible: bool = False` 过于乐观）、`register_stream()` 第 111–127 行、`unregister_stream()` 第 129–131 行（无变更监听、无边界准入阻断、无版本号递增）。
  - `temp_review_phase2/phase255_r3_1/diagnostics/workspace_clear_authorization.py`：`WorkspaceClearBoundaryManager.__init__()` 第 142–166 行（仅向 `worker_registry` 与 `tx_coordinator` 注册监听，遗漏 `stream_registry`）、`acquire_authorization()` 第 177–266 行（未阻断 Stream 变更，也未检查 Stream 注册表状态）。
- **触发条件**：清理边界建立并完成 Stream 同步后，另一线程调用 `sr.register_stream(...)` 或修改 Stream 捕获状态，现有 token 仍保持有效，清理流程继续执行 `_cuda_clearCublasWorkspaces()`。
- **原有测试为何未覆盖**：R3.1 的 `test_graph_capture_fail_closed.py` 仅在获取 token 前静态注册 Stream，未测试授权后动态注册/注销/替换 Stream 或默认构造时的外部 Stream 保守策略。
- **本阶段修复方式**：将 `ManagedStreamRegistry` 默认值改为 `unmanaged_external_streams_possible=True`（保守 Fail-Closed）；所有 Stream 注册、注销、替换、捕获状态变化及注册表可用性变化均接入统一边界协调器，边界激活期间阻断变更（`StreamAdmissionError`），边界外变更递增 `epoch` 并使旧 token 失效。
- **可验证条件**：新增对比测试证明 R3.1 旧逻辑在授权后注册新 Stream 仍放行清理，而 R3.1.1 新逻辑阻断注册或吊销旧 token 且 `clear_api_call_count == 0`。

## 3. 问题 B：最终授权检查与实际调用清理 API 之间存在 TOCTOU 竞态窗口（确认存在）

- **精确文件路径与行号**：
  - `temp_review_phase2/phase255_r3_1/diagnostics/workspace_clear_adapter.py`：`safe_clear_cublas_workspaces_v2()` 第 290–318 行。第 291 行调用 `boundary_manager.validate_token(token, device_str)` 在返回时即释放了 `boundary_manager._lock`；随后第 297–317 行在**未持有临界区锁**的情况下执行 `tx_recheck`、`w_recheck`、`get_allocator_stats` 与 `clear_fn()`。
- **触发条件**：使用 `threading.Event` 在 Step 8 `validate_token()` 返回后、Step 9 `clear_fn()` 执行前暂停主线程，另一线程在此窗口调用 `revoke_active_boundary()` 或变更运行时状态，主线程恢复后仍在无效授权下执行了 `clear_fn()`。
- **原有测试为何未覆盖**：R3.1 的 `pre_clear_hook` 在 Step 8 **之前**触发吊销，未在 Step 8 与 Step 9 之间注入并发事件。
- **本阶段修复方式**：在 `WorkspaceClearBoundaryManager` 中实现原子上下文管理器 `cleanup_critical_section(token, device_str, ...)`，在持续持有统一协调锁期间依次完成 token/epoch/事务/线程/Stream/Graph Capture 终检与 `clear_fn()` 执行，退出时在 `finally` 中消费/吊销 token 并释放锁，彻底消除 TOCTOU 窗口。
- **可验证条件**：使用确定性 `Event`/`Barrier` 测试验证旧逻辑可在 Step 8→Step 9 窗口穿透执行，新临界区在任何竞态顺序下均保证不安全状态 `clear_api_call_count == 0`，且撤销/新任务必须等待临界区结束或被拒绝。

## 4. 问题 C：已异常退出的工作线程被注册表误判为安全完成（确认存在）

- **精确文件路径与行号**：
  - `temp_review_phase2/phase255_r3_1/diagnostics/worker_registry.py`：`ManagedWorkerRegistry.inspect_state()` 第 208–295 行（关键行：255–256、270–285）。虽然第 256 行收集了 `errored_workers`，但第 278 行与第 280–284 行的 `status` 与 `all_joined` 仅检查 `alive_workers`、`join_failed_workers` 与 `unjoined_workers`，完全忽略 `errored_workers`，导致异常退出且已 `join` 的线程仍返回 `state_trusted=True, all_joined=True, status="ALL_WORKERS_JOINED"`。
- **触发条件**：工作线程抛出异常退出并被 `join_worker()` 回收后，调用 `acquire_authorization()` + `safe_clear_cublas_workspaces_v2()`，适配器只检查 `state_trusted` 与 `all_joined`，直接放行清理。
- **原有测试为何未覆盖**：R3.1 的 `test_worker_join_timeout.py` 仅测试了 `run_guarded_worker_and_clear()` 包装函数的直接拦截，未测试异常线程 `join` 后直接通过 `acquire_authorization()` / `safe_clear_cublas_workspaces_v2()` 申请清理的路径。
- **本阶段修复方式**：引入显式五态枚举 `JOINED_SUCCESSFULLY` / `JOINED_WITH_EXCEPTION` / `ALIVE` / `JOIN_FAILED` / `UNKNOWN`；`inspect_state()` 将任何 `JOINED_WITH_EXCEPTION`、异常信息丢失或异常线程被非法注销的情形一律判定为不安全（`all_workers_safe=False`），阻断授权与清理。
- **可验证条件**：对比测试展示 R3.1 旧逻辑放行已 `join` 的异常工作线程清理（`clear_api_call_count == 1`），R3.1.1 新逻辑严格拒绝（`clear_api_call_count == 0`）。

## 5. 问题 D：BoundaryManager、WorkerRegistry 与 TransactionCoordinator 存在锁顺序反转死锁风险（确认存在）

- **精确文件路径与行号**：
  - 路径 1（正向：`BoundaryManager._lock` → `WorkerRegistry._lock` / `TransactionCoordinator._lock`）：`workspace_clear_authorization.py` `acquire_authorization()` 第 184–224 行，在持有 `self._lock` 时依次调用 `tx_coordinator.inspect_state()`、`worker_registry.inspect_state()`、`block_new_workers()`、`block_new_transactions()`。
  - 路径 2（反向：`WorkerRegistry._lock` / `TransactionCoordinator._lock` → `BoundaryManager._lock`）：`worker_registry.py` 第 109–121 行与 134–138 行（在持有 `self._lock` 时调用 `self._notify_mutation(...)`）；`workspace_clear_authorization.py` `TransactionCoordinator.begin_transaction()` 第 74–83 行与 `end_transaction()` 第 86–90 行（在持有 `self._lock` 时调用 `self._notify_mutation(...)`），而回调 `BoundaryManager._on_runtime_mutation()`（第 168 行）随即尝试获取 `BoundaryManager._lock`！
- **触发条件**：线程 A 执行 `acquire_authorization()` 获取 `BoundaryManager._lock` 后正准备获取 `WorkerRegistry._lock`（或 `TransactionCoordinator._lock`），同时线程 B 执行 `start_managed_worker()`（或 `begin_transaction()`）已持有 `WorkerRegistry._lock`（或 `TransactionCoordinator._lock`）并在回调中尝试获取 `BoundaryManager._lock`，形成经典 AB-BA 循环等待死锁。
- **原有测试为何未覆盖**：R3.1 未构造“线程 A 申请授权 + 线程 B 同时启动工作线程/事务”的 `Barrier` 确定性并发测试，也未进行 1000 次高并发压力循环。
- **本阶段修复方式**：彻底移除“持锁调用外部回调”模式，建立严格单向全局锁顺序（`Level 1: BoundaryManager._coord_lock` → `Level 2: Transaction / Worker / Stream Registry._lock`，详见 `LOCK_ORDER_ANALYSIS.md`），所有状态变更与清理授权均按同一全序获取锁，从构造上消除循环等待。
- **可验证条件**：确定性锁顺序演示 + 1000 次高并发压力测试零死锁、零超时、全部线程退出、全部锁释放。
