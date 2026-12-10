# Phase 2.5.5-R3.1.10 完整回归测试报告

## 1. 单元测试汇总（78/78 PASS = 75 原有 + 3 新增）

| 套件 | 退出码 | 用例数 | PASS | FAIL | SKIP | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `01_test_clear_api_ttl_guard` | 0 | 10 | 10 | 0 | 0 | 0.0864s |
| `02_test_stream_lock_ttl_race` | 0 | 7 | 7 | 0 | 0 | 0.081s |
| `03_test_capability_ttl_semantics` | 0 | 10 | 10 | 0 | 0 | 0.0834s |
| `04_test_capability_toctou` | 0 | 9 | 9 | 0 | 0 | 0.2228s |
| `05_test_capability_attacks_24` | 0 | 24 | 24 | 0 | 0 | 0.0857s |
| `06_test_ast_scanner_regression` | 0 | 7 | 7 | 0 | 0 | 0.096s |
| `07_test_cross_component_regression` | 0 | 11 | 11 | 0 | 0 | 0.0832s |
| `08_unittest_discover_all` | 0 | 78 | 78 | 0 | 0 | 0.3166s |
| `09_ast_scanner_cli` | 0 | N/A | PASS | 0 | 0 | 0.0518s |
| `10_structural_audit_cli` | 0 | N/A | PASS | 0 | 0 | 0.0605s |
| `11_concurrency_stress_r3110` | 0 | N/A | PASS | 0 | 0 | 0.1645s |

## 2. 10 组并发压力测试汇总（`tests/run_concurrency_stress_r3110.py`，固定种子 `20261208`）

| 压力套件 | 试验次数 | 状态 | 详细统计 |
|---|---:|---|---|
| `suite_1_real_cs_vs_revocation_barrier` | 30 | PASS | `{"cleanup_wins": 0, "revoke_wins": 30}` |
| `suite_2_ttl_expiry_vs_unregister_concurrent` | 25 | PASS | `{"deleted_before_expiry": 25, "refused_at_or_after_expiry": 0}` |
| `suite_3_concurrent_double_unregister` | 20 | PASS | `{}` |
| `suite_4_admission_flood_during_clear` | 15 | PASS | `{"blocked_total": 45}` |
| `suite_5_multi_acquire_contention` | 15 | PASS | `{}` |
| `suite_6_exception_exit_vs_revocation` | 20 | PASS | `{}` |
| `suite_7_cross_tx_replay_stress` | 20 | PASS | `{"distinct_tx_caps": 20}` |
| `suite_8_full_adapter_clear_cycles` | 20 | PASS | `{"cleared": 20}` |
| `suite_9_clear_api_ttl_final_gate_stress` | 20 | PASS | `{"expired_refused": 10, "valid_allowed": 10}` |
| `suite_10_level2_stream_lock_wait_ttl_expiry_stress` | 20 | PASS | `{"expired_refused": 10, "valid_deleted": 10, "true_contention_confirmed": 20}` |

- 活跃线程数：`threads_before=1`, `threads_after=1`, `orphan_threads=0`
- 总耗时：`0.0803s`，死锁数：`0`，全部通过：`True`。
