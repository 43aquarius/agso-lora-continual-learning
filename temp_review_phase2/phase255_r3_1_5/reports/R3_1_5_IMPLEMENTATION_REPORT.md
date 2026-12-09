# Phase 2.5.5-R3.1.5 实现报告：移除生产状态注入接口与建立原子状态写入边界

## 1. 背景与漏洞根因（R3.1.4 复现）

在 Phase 2.5.5-R3.1.4（基线提交 `374e55b7ecc136559c5c7741e2414195c27ce421`）只读复现（原始日志见 `logs/vulnerability_reproduction.log`）中，确认存在以下生产安全缺陷：

1. **生产测试注入后门**：`CleanupStateMachine.inject_state_for_test(bogus_state, mark_corrupted=...)` 直接暴露于生产状态机。由于 `WorkspaceClearBoundaryManager` 暴露了只读 `coord_lock`，任意调用方只需执行 `with bm.coord_lock.hold(): bm.state_machine.inject_state_for_test("MALICIOUS_STATE")` 即可将生产 `_state` 篡改为非法字符串 `"MALICIOUS_STATE"` 并写入伪造历史。
2. **裸布尔 `corrupted` 恢复绕过**：`reset_to_idle(..., allow_corrupted_recovery=True)` 允许持有 `coord_lock` 的普通调用方仅凭布尔参数清除 `_corrupted` 标记并将受损状态机重置回 `IDLE`。
3. **核心状态属性未受保护**：`_state`、`_corrupted`、`_history` 未纳入 `_PROTECTED_ATTRS`，在 R3.1.4 中直接执行 `bm.state_machine._state = "DIRECT_ATTR_POISON"` 与 `_history = []` 均可成功。
4. **分散状态写入与非原子提交**：R3.1.4 中存在 14 处分散的 `self._state = ...` 与 13 处 `self._history.append(...)`，且非法迁移时会就地改写状态为 `ABORTED` 并追加记录。

## 2. R3.1.5 核心架构改动（仅改 2 个模块）

在 `temp_review_phase2/phase255_r3_1_5/diagnostics/` 中，仅修改 `cleanup_state_machine.py` 与 `workspace_clear_authorization.py`（完整 diff 见 `artifacts/r314_vs_r315_*.diff`），其余 4 个模块（`__init__.py`、`stream_registry.py`、`worker_registry.py`、`workspace_clear_adapter.py`）与 R3.1.4 逐字节一致：

1. **彻底移除生产测试注入与布尔恢复绕过**：
   - 从 `CleanupStateMachine` 中永久删除 `inject_state_for_test()` 及 `reset_to_idle()` 的 `allow_corrupted_recovery` 参数；不保留任何下划线变体或 `test_mode` 布尔开关。
   - 新增 `CorruptedStateMachineError(InvalidStateTransitionError)`：一旦进入 corrupted 状态，所有操作（`transition`、`transition_or_raise`、`assert_state_is`、`abort`、`reset_to_idle`、`acquire_authorization`）均永久 fail-closed，不可通过普通 API 清除。
2. **建立唯一原子状态写入入口 `_commit_transition()`**：
   - 所有合法状态变更均收敛至 `_commit_transition(expected_from, target, reason, op_name)`。
   - 在 Level 1 owner lock 与 Level 2 `_lock` 双重保护下依次校验：非 corrupted 且当前状态为 `CleanupState` -> `expected_from` 匹配 -> `target` 为合法 `CleanupState` 枚举 -> `target in ALLOWED_TRANSITIONS[cur]`。
   - 任何非法目标或不允许的迁移均立即抛出 `InvalidStateTransitionError`，且 **`_state`、`_history`、`_corrupted` 100% 保持不变**。
   - `_history` 改为不可变 `tuple`（元素为 frozen `StateTransitionRecord`），通过 `_write_state_atomic()` 与 `_write_history_atomic()` 提交；任一步骤抛出异常时在 `except` 中原子回滚 `_state` 与 `_history` 至 `(prev_state, prev_history)`。
3. **全面保护核心状态属性与 `BoundaryManager` 类型校验**：
   - 将 `_state`、`state`、`history`、`_history`、`_corrupted`、`is_corrupted` 全部加入 `CleanupStateMachine._PROTECTED_ATTRS`，阻断普通赋值与删除。
   - `WorkspaceClearBoundaryManager._require_initialized()` 额外校验 `isinstance(self._state_machine, CleanupStateMachine)` 且 `not self._state_machine.is_standalone_test_mode`，彻底杜绝测试夹具混入生产路径；异常退出与 `finally` 路径在 `is_corrupted` 为真时不再尝试重置受损状态机。
4. **独立测试能力隔离**：
   - 将独立测试夹具 `IsolatedTestStateMachine` 仅置于 `tests/_helpers.py` 中（非 `CleanupStateMachine` 子类），与生产 `diagnostics/` 完全隔离。
