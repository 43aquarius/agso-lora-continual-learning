# Phase 2.5.5-R3.1.9 独立审核复现指南

1. **校验全部交付文件完整性**：
   ```bash
   cd temp_review_phase2/phase255_r3_1_9
   sha256sum -c SHA256SUMS
   ```
2. **审查与 R3.1.8 的代码差异**：
   ```bash
   diff -ruN ../phase255_r3_1_8/diagnostics diagnostics
   ```
3. **运行全部 75 项单元测试**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261208 python3 -m unittest discover -s tests -p "test_*.py" -v
   ```
4. **运行 AST 扫描与结构安全审计**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/production_test_interface_inventory.py diagnostics
   PYTHONDONTWRITEBYTECODE=1 python3 diagnostics/additional_audit_scripts.py
   ```
5. **运行 10 组确定性并发压力测试**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261208 python3 tests/run_concurrency_stress_r319.py
   ```
6. **核验仓库保护基线**：确认 `main` 仍为 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`、`train_loop4.py` Blob SHA 仍为 `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`、`phase253_r1/` 至 `phase255_r3_1_8/` 无任何变更。
