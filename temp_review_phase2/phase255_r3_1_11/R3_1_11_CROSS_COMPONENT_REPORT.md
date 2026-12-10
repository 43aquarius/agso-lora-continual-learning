# Phase 2.5.5-R3.1.11 跨组件安全回归报告

全部 10 个核心安全组件（`CleanupStateMachine`、`TransactionCoordinator`、`ManagedWorkerRegistry`、`ManagedStreamRegistry`、`WorkspaceClearBoundaryManager`、`WorkspaceClearAuthorization`、`WorkspaceClearAdapter`、`OrderedRLock`、`AdmissionGate`、`InternalCleanupCapability`）跨组件回归全部 PASS：

- `test_cross_component_regression.py`：11/11 PASS
- `test_capability_attacks_24.py`：24/24 PASS
- `test_capability_ttl_semantics.py`：10/10 PASS
- `test_capability_toctou.py`：9/9 PASS
- `test_clear_api_ttl_guard.py`（A1–A9 + C1）：10/10 PASS
- `test_stream_lock_ttl_race.py`（主测试 + B1–B6）：7/7 PASS
- `test_ast_scanner_regression.py`：7/7 PASS
- `test_ast_control_flow_security.py`（T01–T23 + Mutation Testing）：24/24 PASS
