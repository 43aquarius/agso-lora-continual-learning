# Phase 2.5.5-R3.1.11 全量回归与并发压测报告

## 1. 全量命令与单元测试汇总（102/102 PASS = 78 原有 + 24 新增）

| 日志文件 | 命令 | 退出码 | 用例数 | PASS | FAIL | SKIP | 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|
| `logs/AST_CONTROL_FLOW_TESTS.log` | `python3 -m unittest -v tests/test_ast_control_flow_security.py` | 0 | 24 | 24 | 0 | 0 | 0.1187s |
| `logs/AST_MUTATION_TESTS.log` | `python3 -m unittest -v tests.test_ast_control_flow_security.TestAstControlFlowSecurityR3111.test_mutation_testing_against_real_production_adapter` | 0 | 1 | 1 | 0 | 0 | 0.099s |
| `logs/FULL_UNITTEST_DISCOVER.log` | `python3 -m unittest discover -s tests -p test_*.py -v` | 0 | 102 | 102 | 0 | 0 | 0.3795s |
| `logs/AST_SCANNER.log` | `python3 diagnostics/production_test_interface_inventory.py diagnostics` | 0 | N/A | PASS | 0 | 0 | 0.0545s |
| `logs/STRUCTURAL_AUDIT.log` | `python3 diagnostics/additional_audit_scripts.py` | 0 | N/A | PASS | 0 | 0 | 0.0656s |
| `logs/CONCURRENCY_STRESS.log` | `python3 tests/run_concurrency_stress_r3111.py` | 0 | N/A | PASS | 0 | 0 | 0.1799s |

## 2. 10 组并发压力测试（`tests/run_concurrency_stress_r3111.py`，种子 `20261208`）

| 套件 | 试验次数 | 状态 | 详细统计 |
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

- `threads_before=1`、`threads_after=1`、`orphan_threads=0`、死锁 `0`、总耗时 `0.095s`。
