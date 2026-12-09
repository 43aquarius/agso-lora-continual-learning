# Phase 2.5.5-R3.1.7 独立审查指南

## 1. 推荐审查顺序

1. **基线漏洞复现核验**：查阅 `logs/baseline_r316_reproduction.log`，确认 R3.1.6 的三项阻断问题（4 处测试钩子、扫描器漏报、TOCTOU 与临界区外删除）均已确定性复现。
2. **代码 Diff 核验**：依次审阅 `artifacts/r316_vs_r317_worker_registry.diff`、`artifacts/r316_vs_r317_workspace_clear_adapter.diff`、`artifacts/r316_vs_r317_stream_registry.diff`、`artifacts/r316_vs_r317_workspace_clear_authorization.diff` 与 `artifacts/r316_vs_r317_production_test_interface_inventory.diff`。
3. **AST 扫描器与白名单复核**：检查 `logs/ast_scanner_r316_baseline.log`（确认命中 4 项 R3.1.6 高危漏报）与 `logs/production_api_inventory.log`（逐项审阅 `audited_allowlist_registry` 中 8 项合法业务回调的 `owner`/`scope`/`reason`）。
4. **原子性与 TOCTOU 证据复核**：检查 `logs/capability_atomicity.log`（22/22 PASS）、`logs/toctou_attacks.log`（7/7 PASS）及 `logs/concurrency_stress.log`（8/8 PASS）。
5. **完整性与边界保护复核**：执行 `sha256sum -c SHA256SUMS`，并核验 `main`、`train_loop4.py` 与全部历史目录均无任何修改。

## 2. 一键独立复现命令

```bash
cd temp_review_phase2/phase255_r3_1_7
sha256sum -c SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/production_test_interface_inventory.py ../phase255_r3_1_6/diagnostics || true
PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/production_test_interface_inventory.py diagnostics
PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/additional_audit_scripts.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONDONTWRITEBYTECODE=1 python3 tests/run_concurrency_stress_r317.py
```
