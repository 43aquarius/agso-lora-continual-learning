# Phase 2.5.5-R3.1.8 全量回归汇总报告

## 1. 全量命令执行摘要（来自 `artifacts/TEST_RESULTS.json`）

- **随机种子**: `20261208`（`PYTHONHASHSEED=20261208`）
- **运行模式**: 严格 CPU-only（`cuda_available=false`, `gpu_used=false`）
- **全量发现测试总数**: **61 项单元测试全部 PASS（0 FAIL, 0 SKIP）**
- **历史安全保证核查**: 未删除任何攻击场景，未放宽任何断言，未修改任何历史阶段目录（`phase253_r1/` 至 `phase255_r3_1_7/` 均保持只读未变）。

## 2. 逐项命令与退出码

| 序号 | 套件名称 | 退出码 | 数量统计 | 日志文件 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `01_ttl_semantics` | `0` | 10/10 PASS (FAIL=0, SKIP=0) | `logs/01_ttl_semantics.log` |
| 2 | `02_revocation_linearization` | `0` | 9/9 PASS (FAIL=0, SKIP=0) | `logs/02_revocation_linearization.log` |
| 3 | `03_capability_attacks_24` | `0` | 24/24 PASS (FAIL=0, SKIP=0) | `logs/03_capability_attacks_24.log` |
| 4 | `04_ast_scanner_regression` | `0` | 7/7 PASS (FAIL=0, SKIP=0) | `logs/04_ast_scanner_regression.log` |
| 5 | `05_cross_component_regression` | `0` | 11/11 PASS (FAIL=0, SKIP=0) | `logs/05_cross_component_regression.log` |
| 6 | `06_full_unittest_discover` | `0` | 61/61 PASS (FAIL=0, SKIP=0) | `logs/06_full_unittest_discover.log` |
| 7 | `07_ast_inventory_cli` | `0` | CLI Exit 0 | `logs/07_ast_inventory_cli.log` |
| 8 | `08_structural_audit_cli` | `0` | CLI Exit 0 | `logs/08_structural_audit_cli.log` |
| 9 | `09_concurrency_stress_r318` | `0` | CLI Exit 0 | `logs/09_concurrency_stress_r318.log` |
