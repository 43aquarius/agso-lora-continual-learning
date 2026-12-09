# Phase 2.5.5-R3.1.9 全量回归汇总报告

- **全量发现测试总数**：**75/75 PASS（0 FAIL, 0 SKIP）**（较 R3.1.8 的 61 项新增 14 项 P1-A / P1-B 确定性测试，历史 61 项零删减、零降级）。
- **逐项执行命令与退出码**（来自 `artifacts/TEST_RESULTS.json`）：

| 序号 | 套件 | 退出码 | 统计 | 日志 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `01_clear_api_ttl_guard` | `0` | 8/8 PASS (FAIL=0, SKIP=0) | `logs/01_clear_api_ttl_guard.log` |
| 2 | `02_stream_lock_ttl_race` | `0` | 6/6 PASS (FAIL=0, SKIP=0) | `logs/02_stream_lock_ttl_race.log` |
| 3 | `03_ttl_semantics` | `0` | 10/10 PASS (FAIL=0, SKIP=0) | `logs/03_ttl_semantics.log` |
| 4 | `04_revocation_linearization` | `0` | 9/9 PASS (FAIL=0, SKIP=0) | `logs/04_revocation_linearization.log` |
| 5 | `05_capability_attacks_24` | `0` | 24/24 PASS (FAIL=0, SKIP=0) | `logs/05_capability_attacks_24.log` |
| 6 | `06_ast_scanner_regression` | `0` | 7/7 PASS (FAIL=0, SKIP=0) | `logs/06_ast_scanner_regression.log` |
| 7 | `07_cross_component_regression` | `0` | 11/11 PASS (FAIL=0, SKIP=0) | `logs/07_cross_component_regression.log` |
| 8 | `08_full_unittest_discover` | `0` | 75/75 PASS (FAIL=0, SKIP=0) | `logs/08_full_unittest_discover.log` |
| 9 | `09_ast_inventory_cli` | `0` | CLI Exit 0 | `logs/09_ast_inventory_cli.log` |
| 10 | `10_structural_audit_cli` | `0` | CLI Exit 0 | `logs/10_structural_audit_cli.log` |
| 11 | `11_concurrency_stress_r319` | `0` | CLI Exit 0 | `logs/11_concurrency_stress_r319.log` |
