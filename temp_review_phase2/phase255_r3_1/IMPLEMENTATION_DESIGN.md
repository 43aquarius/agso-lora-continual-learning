# Phase 2.5.5-R3.1 实现设计说明（IMPLEMENTATION_DESIGN）

## 1. 模块划分

本阶段在 `temp_review_phase2/phase255_r3_1/diagnostics/` 下构建四个职责分离的安全基础设施模块，完全独立于历史 R3 文件与正式生产脚本 `train_loop4.py`：

1. **`worker_registry.py`（`ManagedWorkerRegistry`）**：
   - 以 `threading.RLock` 保护线程注册表，提供显式四态退出枚举 `WorkerExitState`（`JOINED`、`ALIVE`、`JOIN_FAILED`、`UNKNOWN`）。
   - 工作线程启动时强制注册，退出时在 `finally` 块中可靠注销并记录 `worker_error`；支持边界准入控制（`block_new_workers()`），在清理边界激活期间拒绝新工作线程启动（抛出 `WorkerAdmissionError`）。
   - `join_worker()` 永不强制杀死 Python 线程；若超时后 `t.is_alive() == True`，返回 `WORKER_STILL_RUNNING`（`ALIVE`）并阻止后续清理；若 `join()` 抛异常，返回 `WORKER_JOIN_FAILED`。
2. **`stream_registry.py`（`ManagedStreamRegistry` 与 `evaluate_single_graph_capture_probe`）**：
   - 将 Graph Capture 检测重构为严格三态枚举 `GraphCaptureState`（`NOT_CAPTURING`、`CAPTURING`、`UNKNOWN`）。
   - 检测函数缺失、不可调用、抛出异常或返回非严格 Python `bool`（如 `None`、`0`、`1`、字符串）均判定为 `UNKNOWN` 并 Fail-Closed 拒绝。
   - 同时检查当前 Stream 与全部已注册受管理 Stream；若任意受管理 Stream 为 `CAPTURING` 或 `UNKNOWN`、注册表不可信、或声明可能存在未受管理的外部 Stream（`unmanaged_external_streams_possible=True`），一律拒绝清理。
3. **`workspace_clear_authorization.py`（`TransactionCoordinator`、`WorkspaceClearToken`、`WorkspaceClearBoundaryManager`）**：
   - `TransactionCoordinator` 管理真实事务状态（`IDLE` / `ACTIVE` / `UNKNOWN`），并在清理边界激活期间阻止新事务开启（`TransactionAdmissionError`）。
   - `WorkspaceClearBoundaryManager` 作为唯一可信协调器，持有独占清理边界锁与内部随机 nonce，仅在事务 `IDLE` 且全部受管理工作线程 `ALL_WORKERS_JOINED` 且锁住准入复核通过后，签发一次性 `WorkspaceClearToken`（绑定 `token_id`、`coordinator_id`、`device_str`、`epoch`、`expires_at_monotonic` 与 `_issuer_nonce`）。
   - 任何实际运行时状态变更（如绕过准入的新事务启动）会推进 `_epoch` 并立即吊销当前活跃令牌；令牌使用一次后即被标记消费并释放独占边界。
4. **`workspace_clear_adapter.py`（`safe_clear_cublas_workspaces_v2` 与 `run_guarded_worker_and_clear`）**：
   - 实现严格的 11 步 Fail-Closed 清理流水线（任何步骤失败即中止，且保证底层清理函数调用次数 `clear_api_call_count == 0`）：
     1. 检查 `torch._C._cuda_clearCublasWorkspaces` 存在性与可调用性（禁止静默回退至 `empty_cache()`）；
     2. 校验 `WorkspaceClearToken`（拒绝 `None`、布尔 `True`、伪造/外源、过期、已消费、设备不匹配或已吊销令牌）；
     3. 复核 `TransactionCoordinator` 实时状态（仅 `IDLE` 放行）；
     4. 复核 `ManagedWorkerRegistry` 实时状态（仅 `state_trusted=True` 且 `all_joined=True` 放行）；
     5. 校验 `ManagedStreamRegistry` 可信度与外部 Stream 约束；
     6. 执行严格三态 Graph Capture 检测（仅 `NOT_CAPTURING` 放行）；
     7. 校验 CUDA 健康探针并执行设备与全部受管理 Stream 同步（同步失败或健康未知一律拒绝，绝不降级为警告）；
     8. 调用私有 API 前再次复核令牌、事务与线程状态（关闭 TOCTOU 竞态窗口）；
     9. 执行 `_cuda_clearCublasWorkspaces()`，独立记录清理耗时、`allocated_bytes` 释放量及是否为 no-op（`was_noop` / `real_workspace_released`）；
     10. 仅在调用方显式设置 `run_empty_cache=True` 时，作为独立动作执行 `gc.collect()` + `empty_cache()` + `synchronize()` 并单独记录 `reserved_bytes` 变化；
     11. 在 `finally` 中可靠消费令牌并释放独占边界。
   - `run_guarded_worker_and_clear()` 替代 R3 中存在穿透漏洞的 C4->C5 流程：线程未 `JOINED` 或存在 `worker_error` 时立即中止，绝不申请令牌或调用清理。

## 2. 可测试性设计

通过 `CudaRuntimeBackend` 依赖注入接口与 `FakeCudaHarness`（精确统计 `clear_api_call_count`、`empty_cache_call_count`、`sync_call_count` 与 `max_observed_clear_concurrency`），在不消耗 Kaggle GPU 配额的前提下完成全部异常路径、竞态、故障注入与 mutation-style 验证。
