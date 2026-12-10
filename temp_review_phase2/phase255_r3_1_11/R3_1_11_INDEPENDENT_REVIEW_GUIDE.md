# Phase 2.5.5-R3.1.11 独立复核指南

在干净工作树检出最新 `origin/review/phase-2-2-temp` 后执行（零 GPU 依赖）：

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=20261208

cd temp_review_phase2/phase255_r3_1_11
sha256sum -c SHA256SUMS
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 diagnostics/production_test_interface_inventory.py diagnostics
python3 diagnostics/additional_audit_scripts.py
python3 tests/run_concurrency_stress_r3111.py
```

重点复核文件：`diagnostics/additional_audit_scripts.py`、`tests/test_ast_control_flow_security.py`、`artifacts/AST_ADVERSARIAL_RESULTS.json`、`artifacts/AST_MUTATION_RESULTS.json`、`artifacts/R310_CORRECTION_DIFF.md` 与 `reports/R3_1_11_FINAL_VERDICT.md`。
