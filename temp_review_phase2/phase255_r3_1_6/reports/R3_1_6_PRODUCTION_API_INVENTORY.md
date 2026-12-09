# Phase 2.5.5-R3.1.6 生产接口与测试后门盘点报告

## 1. 静态 AST 盘点方法

使用 `diagnostics/production_test_interface_inventory.py` 对 `phase255_r3_1_5/diagnostics/`（基线）与 `phase255_r3_1_6/diagnostics/`（修复后）执行 AST 语法树全量扫描，覆盖：

- 全部方法/函数名称与参数名称中的高危关键词：`inject_`、`test_only`、`bypass_`、`force_`、`unsafe_`、`override_`、`set_state`、`reset_state`、`restore_state`、`mark_corrupted`、`clear_corrupted`、`fault_injection`、`debug_hook`、`skip_gate`、`skip_admission`、`ignore_admission`、`internal_override`。
- 全部生产模块中对 `_state`、`_history`、`_corrupted`、`_workers`、`_streams`、`_transactions` 的直接属性赋值语句。

完整原始扫描日志留存于 `logs/production_api_inventory.log`。

## 2. R3.1.5 基线发现项与 R3.1.6 处置总表

| 组件 | 文件 | 方法/参数 | 可见性 | 作用 | 生产可调用 | 能绕过准入 | 能制造非法状态 | 修复方案 | 测试证据 |
|---|---|---|---|---|---|---|---|---|---|
| ManagedWorkerRegistry | worker_registry.py | `inject_unknown_state()` | public | 将指定 Worker 注入 UNKNOWN 状态 | 是 | 否 | 是 | 彻底删除 + 封闭类 + 属性保护 | `test_worker_registry_production_api.py` (A1) |
| ManagedWorkerRegistry | worker_registry.py | `inject_inconsistent_state()` | public | 制造存活标志与退出状态矛盾 | 是 | 否 | 是 | 彻底删除 + 封闭类 + 属性保护 | `test_worker_registry_production_api.py` (A1) |
| ManagedWorkerRegistry | worker_registry.py | `inject_missing_exception_info()` | public | 擦除异常退出 Worker 的异常信息 | 是 | 否 | 是 | 彻底删除 + 封闭类 + 属性保护 | `test_worker_registry_production_api.py` (A1) |
| ManagedWorkerRegistry | worker_registry.py | `force_unregister_worker_unsafe()` | public | 绕过 join 强制移除存活 Worker | 是 | 是 | 是 | 彻底删除 + 封闭类 + 属性保护 | `test_worker_registry_state_integrity.py` (A2) |
| TransactionCoordinator | workspace_clear_authorization.py | `inject_unknown_state()` | public | 注入非法/未知事务状态 | 是 | 否 | 是 | 彻底删除 + 封闭类 + 属性保护 | `test_transaction_coordinator_production_api.py` (A3) |
| TransactionCoordinator | workspace_clear_authorization.py | `inject_inspect_exception()` | public | 使 `inspect_state()` 抛出人为异常 | 是 | 否 | 是 | 彻底删除 + 独立测试替身隔离 | `test_transaction_coordinator_production_api.py` (A3) |
| TransactionCoordinator | workspace_clear_authorization.py | `begin_transaction(bypass_admission_for_test=...)` | public param | Gate 关闭时绕过事务准入检查 | 是 | 是 | 是 | 彻底删除参数，强制真实准入检查 | `test_transaction_admission_no_bypass.py` (A4) |
| ManagedStreamRegistry | stream_registry.py | `register_stream(..., bypass_admission_for_test=...)` | public param | Gate 关闭时强行注册新 Stream | 是 | 是 | 是 | 彻底删除参数 | `test_stream_registry_no_bypass.py` (A5, A6) |
| ManagedStreamRegistry | stream_registry.py | `replace_stream(..., bypass_admission_for_test=...)` | public param | Gate 关闭时强行替换既有 Stream | 是 | 是 | 是 | 彻底删除参数 | `test_stream_registry_no_bypass.py` (A5, A7) |
| ManagedStreamRegistry | stream_registry.py | `unregister_stream(..., bypass_admission_for_test=...)` | public param | Gate 关闭时无授权强行注销 Stream | 是 | 是 | 是 | 删除参数；合法内部清理改由 `unregister_stream_authorized(cleanup_capability=...)` | `test_stream_internal_cleanup_capability.py` (A5, A8) |
| ManagedStreamRegistry | stream_registry.py | `update_stream_capture_probe(..., bypass_admission_for_test=...)` | public param | Gate 关闭时篡改图捕获探针 | 是 | 是 | 是 | 彻底删除参数 | `test_stream_registry_admission_integrity.py` (A5, A6) |
| ManagedStreamRegistry | stream_registry.py | `set_unmanaged_external_streams_possible(..., bypass_admission_for_test=...)` | public param | Gate 关闭时篡改外部流信任标志 | 是 | 是 | 是 | 彻底删除参数 | `test_stream_registry_admission_integrity.py` (A5, A6) |
| CleanupStateMachine | cleanup_state_machine.py | `_mark_corrupted_internal()` | private | 内部标记状态机损坏 | 否（私有） | 否 | 受控 | 内联至受控迁移路径，消除独立符号 | `test_r315_regression.py` (A14) |

## 3. 修复前后量化对比

| 指标 | R3.1.5 基线 | R3.1.6 修复后 |
|---|---|---|
| 公开禁用测试注入方法数 | 6 | 0 |
| 公开布尔准入绕过参数数 | 6 | 0 |
| 公开高危测试后门总数 | 12 | 0 |
| 私有 `mark_corrupted` 符号数 | 1 | 0 |
| 非受控直接内部状态赋值数 | 0 | 0 |
| 生产组件类封闭覆盖率（`__init_subclass__`） | 2 / 5 | 5 / 5（外加 `InternalCleanupCapability`） |
