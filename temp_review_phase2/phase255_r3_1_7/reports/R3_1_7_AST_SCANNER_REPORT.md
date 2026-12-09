# Phase 2.5.5-R3.1.7 AST 扫描器设计与自测报告

## 1. R3.1.6 扫描器漏报根因

R3.1.6 扫描器仅匹配前缀 `override_` 与字面量 `debug_hook`，既未覆盖后缀 `_override`、`_hook`，也未对外部 Callable 参数调用、局部别名传递、`**kwargs` 与动态 `setattr` 建立结构化 AST 分析，导致漏报了 R3.1.6 中残留的 4 处生产测试钩子。

## 2. R3.1.7 AST 扫描器架构（`diagnostics/production_test_interface_inventory.py`）

- **14 组前后缀命名模式**：覆盖 `inject_`、`_inject_`、`_for_test`、`test_only`、`test_hook`/`test_callback`/`test_mode`、`_hook`、`_override`/`override_`、`bypass_`、`force_`、`unsafe_`、`debug_`、`fault_injection`、`set_state`/`reset_state`/`restore_state`/`mark_corrupted`/`clear_corrupted`、`mock_`/`patch_`、`skip_gate`/`skip_admission`/`ignore_admission`/`internal_override`。
- **结构化 AST 分析**：检测参数类型注解含 `Callable` 或回调命名且在函数体内被直接或经由局部别名调用；检测非 `__init_subclass__` 函数的 `**kwargs`；检测动态 `setattr()`；检测对 9 个敏感状态属性的直接赋值。
- **10 字段标准化输出**：每条命中均输出 `file`、`line`、`symbol`、`matched_pattern`、`param_name`、`accepts_external_callable`、`invokes_external_callable`、`affects_state_auth_or_lifecycle`、`risk_level`、`verdict` 与 `reason`。

## 3. 回归自测与对照扫描结果（`logs/ast_scanner.log`）

- **9 / 9 自测样例全部 PASS**：100% 命中 `join_fn_override`、`pre_critical_section_hook`、`inside_critical_section_hook`、`test_callback`、`bypass_admission_for_test`、`unsafe_reset_state`、`**kwargs` 夹带、别名传递回调、包装函数动态 `setattr`；同时正确将合法 `start_managed_worker(target)` 归类为 `ALLOWLISTED` 而非误报为 `HIGH`。
- **对照扫描 R3.1.6 目录**（`logs/ast_scanner_r316_baseline.log`）：精确命中全部 **4 处高危漏报**。
- **扫描 R3.1.7 生产目录**（`logs/production_api_inventory.log`）：**`high_risk_count: 0`**、**`medium_risk_count: 0`**、**`direct_state_writes_count: 0`**、**`allowlisted_count: 8`**（全部经人工复核并登记 `owner`/`scope`/`reason`）。
