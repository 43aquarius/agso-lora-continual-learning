# Phase 2.5.5-R3.1.7：生产测试钩子彻底隔离、Capability 原子授权与撤销竞态法证修复

## 阶段摘要

本目录为 `43aquarius/agso-lora-continual-learning` 分支 `review/phase-2-2-temp` 的 Phase 2.5.5-R3.1.7 独立交付目录，完整修复 R3.1.6 独立审查指出的三项阻断问题：

1. **移除全部残留生产测试钩子**：从 `diagnostics/worker_registry.py` 移除 `join_fn_override`，从 `diagnostics/workspace_clear_adapter.py` 移除 `pre_critical_section_hook`、`inside_critical_section_hook` 与 `join_fn_override`，并将并发中途攻击测试迁移至独立测试夹具 `tests/_helpers.py::SynchronizedTestBackend`。
2. **重写 AST 生产接口深度扫描器**：`diagnostics/production_test_interface_inventory.py` 全面覆盖前后缀命名模式（含 `_hook`、`_override`、`override_*` 等）及结构化 AST 分析（外部 Callable 调用、别名追踪、`**kwargs`、动态 `setattr`、直接状态写入），实测 100% 命中 R3.1.6 全部 4 处漏报钩子，在 R3.1.7 生产目录下高危与中危未解释命中均为 `0`。
3. **修复 `InternalCleanupCapability` TOCTOU 竞态与临界区外使用缺陷**：`unregister_stream_authorized()` 原子委托至 `WorkspaceClearBoundaryManager.execute_authorized_stream_unregister()`，在持续持有 Level 1 `_coord_lock` 下一次性完成初始化、活动边界、真实清理临界区（`_in_critical_section=True`）、持有线程匹配、未撤销/未消费、协调器/令牌/epoch/nonce 核验以及 Level 2 `StreamRegistry._lock` 下的 Stream 注销，与 `revoke_active_boundary()` 严格线性化。

## 关键验证指标（CPU-only，随机种子 `20261208`）

- 基线 R3.1.6 三个阻断问题复现：`logs/baseline_r316_reproduction.log`（`all_three_r316_blockers_reproduced: true`）
- AST 扫描器：R3.1.6 命中 `4` 处高危漏报；R3.1.7 生产目录 `0` 高危、`0` 中危、`0` 直接状态写入（`logs/production_api_inventory.log`）
- 单元/安全/扫描器/Capability/TOCTOU/跨组件/回归测试：**82 / 82 PASS**（`logs/full_test_execution.log`）
- 确定性并发压力测试：**8 / 8 PASS**（`logs/concurrency_stress.log`）
- 最终裁决：**`READY_FOR_INDEPENDENT_REVIEW`**（非 CUDA 安全认证，未启动 M1–M5 正式实验）

## 复现命令

```bash
cd temp_review_phase2/phase255_r3_1_7
PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/production_test_interface_inventory.py diagnostics
PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/additional_audit_scripts.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 tests/run_concurrency_stress_r317.py
sha256sum -c SHA256SUMS
```
