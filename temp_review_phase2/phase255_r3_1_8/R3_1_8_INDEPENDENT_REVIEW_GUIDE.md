# Phase 2.5.5-R3.1.8 独立审核复现指南

独立审核人可在任意无 GPU 的 Python 3.11 环境中按以下步骤完整复现本阶段全部证据：

1. **校验文件完整性**：
   ```bash
   cd temp_review_phase2/phase255_r3_1_8
   sha256sum -c SHA256SUMS
   ```
2. **核查与 R3.1.7 的代码差异**：
   ```bash
   diff -ruN ../phase255_r3_1_7/diagnostics diagnostics
   ```
   确认仅修改了 `stream_registry.py`、`workspace_clear_authorization.py`、`production_test_interface_inventory.py` 与 `additional_audit_scripts.py`，且未引入任何 `clock_override` 或测试钩子。
3. **运行全量单元测试（61 项）**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261208 python3 -m unittest discover -s tests -p "test_*.py" -v
   ```
4. **运行 AST 扫描与结构审计**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/production_test_interface_inventory.py diagnostics
   PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/additional_audit_scripts.py
   ```
5. **运行 8 组确定性并发压力测试**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261208 python3 tests/run_concurrency_stress_r318.py
   ```
6. **核查仓库保护基线**：确认 `main` 仍为 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`，`kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` Blob SHA 仍为 `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`，且 `phase253_r1/` 至 `phase255_r3_1_7/` 无任何修改。
