# Phase 2.5.5-R3.1.10 第三方独立复核指南

在干净工作树检出最新 `origin/review/phase-2-2-temp` 后，执行以下命令即可完整复现本阶段全部结果（零 GPU 依赖）：

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=20261208

# 1. 验证 SHA256SUMS 完整性
cd temp_review_phase2/phase255_r3_1_10
sha256sum -c SHA256SUMS

# 2. 运行全部 78 项单元测试
python3 -m unittest discover -s tests -p "test_*.py" -v

# 3. 运行 AST 生产接口扫描与升级后法证结构审计
python3 diagnostics/production_test_interface_inventory.py diagnostics
python3 diagnostics/additional_audit_scripts.py

# 4. 运行 10 组并发压力测试（含真实非阻塞探测 suite_10）
python3 tests/run_concurrency_stress_r3110.py
```

关键复核产物：`artifacts/INDEPENDENT_R319_RERUN.json`、`artifacts/LOCK_CONTENTION_TRACE.json`、`artifacts/FINAL_CLEAR_GATE_LOCK_AUDIT.json`、`artifacts/diff_r319_vs_r3110_diagnostics.diff` 与 `reports/R3_1_10_FINAL_VERDICT.md`。
