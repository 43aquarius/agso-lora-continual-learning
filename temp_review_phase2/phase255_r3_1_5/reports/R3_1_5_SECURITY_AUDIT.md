# Phase 2.5.5-R3.1.5 安全审计报告

## 1. 核心安全原则

**持有真实协调锁（`bm.coord_lock`）仅代表获得并发同步权限，绝不代表获得绕过状态迁移矩阵或直接写入生产状态的权限。**

## 2. R3.1.4 全量状态写入点与测试接口搜索结果

对 `phase255_r3_1_4/diagnostics/` 全部 6 个模块执行 17 类关键字扫描（原始记录见 `logs/vulnerability_reproduction.log`）：

- 在 `cleanup_state_machine.py` 中定位到 `inject_state_for_test`（第 564 行）、`allow_corrupted_recovery`（第 535 行）、14 处 `_state =`、4 处 `_corrupted =`、13 处 `_history.append`。R3.1.5 已全部清理并收敛至唯一原子入口 `_commit_transition()`。
- 在 `stream_registry.py` 与 `workspace_clear_authorization.py` 中存在用于准入门控模拟的 `bypass_admission_for_test` 参数（非状态机状态写入入口）；为保证 R3.1.2–R3.1.4 历史回归兼容，本阶段未改动其签名，已在 `R3_1_5_LIMITATIONS.md` 中如实披露供后续审查评估。

## 3. 攻击矩阵 A1–A12 审计结果

| 攻击编号 | 攻击向量 | R3.1.5 防护与实测结果 | 证据日志 |
| :--- | :--- | :--- | :--- |
| A1 | 持有真实 `bm.coord_lock` 调用 `inject_state_for_test()` | 方法不存在（`AttributeError`），状态/历史/corrupted 零变化，清理 API 0 调用 | `logs/state_injection_attack_matrix.log` |
| A2 | 不持有协调锁调用测试注入接口 | 方法不存在（`AttributeError`），状态不变 | `logs/state_injection_attack_matrix.log` |
| A3 / A4 | 直接赋值或删除 `_state`、`_history`、`_corrupted` 等 12 个字段 | 全部抛出 `AttributeError` | `logs/attribute_write_attack.log` |
| A5 | 将 `IsolatedTestStateMachine` / `standalone` / 子类安装到生产 BM | 属性写拦截 + 子类封闭 + `_require_initialized()` 类型校验三重阻断 | `logs/state_injection_attack_matrix.log` |
| A6 | 伪造状态迁移（未知字符串、伪枚举、`None`、非法跳转） | 全部抛 `InvalidStateTransitionError`，`_state`/`_history`/`_corrupted` 零变化 | `logs/state_injection_attack_matrix.log` |
| A7 | 历史记录污染（替换、清空、追加、修改返回副本） | 内部为不可变 `tuple`，`history()` 返回深拷贝，直接写/删抛 `AttributeError` | `logs/history_integrity.log` |
| A8 | `corrupted` 绕过（属性修改、`allow_corrupted_recovery=True`、非法恢复） | 终态 fail-closed（`CorruptedStateMachineError`），旧参数抛 `TypeError` | `logs/corrupted_state_attack.log` |
| A9 | 16 线程并发状态污染 + 合法迁移竞争 | 0 错误、0 死锁、终态 `IDLE`、历史严格一致 | `logs/state_injection_attack_matrix.log` |
| A10 | 正常生产清理端到端流程 | 7 步迁移完整通过，清理成功，锁与门控全部恢复 | `logs/state_injection_attack_matrix.log` |
| A11 | 状态迁移全链路异常注入（记录构造/状态写/历史写/清理前钩子） | `_state` 与 `_history` 原子回滚，0 未授权清理 | `logs/history_integrity.log` |
| A12 | R3.1.4 owner lock / BM 引用 / LIFO / 清理事务全量回归 | 25/25 跨版本用例全部通过 | `logs/r314_regression.log` |
