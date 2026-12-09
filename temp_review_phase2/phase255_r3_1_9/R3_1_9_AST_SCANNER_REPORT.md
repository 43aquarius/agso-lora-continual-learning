# Phase 2.5.5-R3.1.9 AST 扫描器与历史漏洞回归报告

- **实时扫描结果**（`logs/09_ast_inventory_cli.log`）：`high_risk_count=0`、`medium_risk_count=0`、`direct_state_writes_count=0`、`allowlisted_count=8`。
- **历史漏洞回归测试**（`logs/06_ast_scanner_regression.log`，7/7 PASS）：
  - R3.1.6 样例（`bypass_admission_for_test`、`set_state_for_test`、直接写 `self._state`）：全部检出。
  - R3.1.7 样例（`join_fn_override`、`pre_critical_section_hook`、`inside_critical_section_hook`）：全部检出。
  - R3.1.8/R3.1.9 样例（`clock_override`、`time_provider_for_test`、`fake_clock`、`*_test_only`、`**kwargs`、动态 `setattr`、别名转发）：全部检出。
  - 合法业务回调（`ManagedWorkerRegistry.start_managed_worker(target)`）：正确归类为 `ALLOWLISTED`，0 误报。
