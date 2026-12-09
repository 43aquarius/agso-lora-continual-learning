# Phase 2.5.5-R3.1.8 AST 扫描器增强与回归报告

## 1. 扫描器增强点（`diagnostics/production_test_interface_inventory.py`）

1. 新增 `clock_or_time_provider_hook` 高危模式，显式捕获 `clock_override`、`time_provider`、`fake_clock`、`test_clock` 等时钟替换参数。
2. 扩展 `SENSITIVE_STATE_ATTRS`，纳入 `_active_token_id`、`_active_token_epoch`、`_active_cleanup_tx_id`、`_active_token_expires_at_monotonic`、`_epoch`、`_consumed_tokens`、`_revoked_tokens`，确保任何直接属性写操作被检出。
3. 保留结构化分析能力：无约束 `**kwargs`、动态 `setattr()`、局部别名回调转发（如 `f = cb_fn; f()`）以及透明可审计的 `AUDITED_ALLOWLIST`。

## 2. 回归样例实测结果（`logs/04_ast_scanner_regression.log`，7/7 PASS）

- **R3.1.6 已知漏洞样例 (`test_d01`)**：检出 `bypass_admission_for_test`、`set_state_for_test` 为 HIGH，并检出直接写 `self._state`。
- **R3.1.7 已知漏洞样例 (`test_d02`)**：检出 `join_fn_override`、`pre_critical_section_hook`、`inside_critical_section_hook` 为 HIGH。
- **R3.1.8 时钟/测试专用样例 (`test_d03`)**：检出 `clock_override`、`time_provider_for_test`、`fake_clock`、`helper_test_only` 为 HIGH。
- **结构绕过样例 (`test_d04`)**：检出 `**kwargs`、动态 `setattr` 与别名回调调用。
- **合法业务回调防误报 (`test_d05`)**：`ManagedWorkerRegistry.start_managed_worker(target)` 归类为 `ALLOWLISTED`，0 HIGH / 0 MEDIUM。
- **实时扫描 R3.1.8 `diagnostics/` (`test_d06`, `logs/07_ast_inventory_cli.log`)**：`high_risk_count=0`，`medium_risk_count=0`，`direct_state_writes_count=0`，`allowlisted_count=8`。
