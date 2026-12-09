# Phase 2.5.5-R3.1.7 生产接口审计报告

## 1. 移除的生产测试钩子清单

| 文件 | 符号 | 移除参数 | 危害 | 处置 | 回归证据 |
|---|---|---|---|---|---|
| `diagnostics/worker_registry.py` | `ManagedWorkerRegistry.join_worker` | `join_fn_override` | 允许外部替换真实 `Thread.join()`，伪造 Worker 退出 | 彻底删除参数与分支，强制执行真实 `thread_obj.join()` | `test_worker_production_api.py` (12/12 PASS) |
| `diagnostics/workspace_clear_adapter.py` | `safe_clear_cublas_workspaces_v3` | `pre_critical_section_hook` | 允许在清理授权前注入任意回调 | 彻底删除参数与调用块 | `test_adapter_hook_removal.py` (11/11 PASS) |
| `diagnostics/workspace_clear_adapter.py` | `safe_clear_cublas_workspaces_v3` | `inside_critical_section_hook` | 允许在持有 Level 1 `_coord_lock` 的清理临界区内执行任意外部回调 | 彻底删除参数与调用块；测试迁移至 `SynchronizedTestBackend` | `test_adapter_hook_removal.py`, `test_cleanup_midflight_attacks.py` |
| `diagnostics/workspace_clear_adapter.py` | `run_guarded_worker_and_clear_v3` | `join_fn_override` | 向 `join_worker()` 透传测试替换回调 | 彻底删除参数与透传 | `test_adapter_hook_removal.py` |

## 2. 合法业务接口与透明白名单审查

全部 8 处经 AST 扫描器登记为 `ALLOWLISTED` 的合法业务/内部接口均经人工逐项复核，详见 `logs/production_api_inventory.log`：

- `ManagedWorkerRegistry.start_managed_worker(target)` 与 `run_guarded_worker_and_clear_v3(worker_target)`：受 Worker AdmissionGate 保护的标准线程入口。
- `ManagedStreamRegistry.replace_stream` / `register_stream` / `update_stream_capture_probe` 的 `is_capturing_fn` 与 `synchronize_fn`：受 Stream AdmissionGate 保护的标准 CUDA 流探针与同步委托。
- `evaluate_single_graph_capture_probe(probe_fn)`：纯只读安全探针，异常时 fail-closed 为 `UNKNOWN`。
- `_run_coordinated(fn)`（3 处）与 `run_coordinated_mutation(fn)`：强制 Level 1 → Level 2 锁序的内部私有协调封装。
- `CleanupStateMachine.__init__(standalone_test_mode)` 与只读属性 `is_standalone_test_mode`：R3.1.4/R3.1.5 独立单元测试隔离开关，生产 `WorkspaceClearBoundaryManager` 在构造期与每次操作前均严格拒绝 `is_standalone_test_mode=True` 的状态机实例。

全部生产函数均不包含 `**kwargs`（除标准 Python 类封闭协议 `__init_subclass__(cls, **kwargs)` 外），不存在任何等效参数别名或隐藏包装器。
