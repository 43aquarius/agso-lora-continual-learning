# Phase 2.5.5-R3.1.7 历史安全能力回归报告

## 1. 回归覆盖与结果

全部历史核心安全机制均在 R3.1.7 中完整保留并通过自动化回归测试（`logs/full_test_execution.log` 与 `logs/concurrency_stress.log`）：

- **R3.1.4 回归**：`CleanupStateMachine` 构造期强制绑定 `owner_lock`（缺失时拒绝）；`OrderedRLock` 严格 LIFO 与锁级别反转拒绝；`BoundaryManager` 核心引用不可替换。
- **R3.1.5 回归**：`CleanupStateMachine` 无 `inject_state_for_test` 与 `_mark_corrupted_internal`；`_history` 保持不可变元组、`history()` 返回防御拷贝；`_state`/`_history`/`_corrupted`/`_owner_lock` 写删均抛 `AttributeError`。
- **R3.1.6 回归**：`ManagedWorkerRegistry` 4 个注入入口、`TransactionCoordinator` 3 个注入/绕过入口、`ManagedStreamRegistry` 5 个 `bypass_admission_for_test` 参数均保持彻底移除状态；正常 Worker 生命周期（`test_worker_production_api.py`）、正常 Stream 生命周期（`S6_legit_stream_lifecycle_8x1000`）、正常 Transaction 生命周期（`S7_legit_tx_lifecycle_8x1000`）与合法清理流程（`test_r316_regression.py`）全部通过。

## 2. 仓库与历史目录保护核验

- 历史目录 `temp_review_phase2/phase253_r1/` 至 `temp_review_phase2/phase255_r3_1_6/` 零修改。
- `main` 分支保持 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` 未变。
- 正式训练脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 保持 Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` / SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` 未变。
