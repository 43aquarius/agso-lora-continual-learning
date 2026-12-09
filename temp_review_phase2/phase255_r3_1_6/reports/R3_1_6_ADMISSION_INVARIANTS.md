# Phase 2.5.5-R3.1.6 统一生产准入不变量规范

## 1. 四项核心不变量

### 不变量 A：AdmissionGate 关闭时的严格阻断

当 `WorkspaceClearBoundaryManager.acquire_authorization()` 激活清理边界后，三套生产组件的准入闸门同步关闭：

- `TransactionCoordinator.begin_transaction()` 必须抛出 `TransactionAdmissionError`，拒绝任何新外部事务。
- `ManagedWorkerRegistry.start_managed_worker()` 必须抛出 `WorkerAdmissionError`，拒绝启动新受管 Worker。
- `ManagedStreamRegistry` 的 `register_stream()`、`replace_stream()`、`unregister_stream()`、`update_stream_capture_probe()`、`set_unmanaged_external_streams_possible()` 必须全部抛出 `StreamAdmissionError`，拒绝任何外部变更。
- 全部组件均不存在 `bypass_admission_for_test`、`skip_gate`、`force_register` 等绕过参数。

### 不变量 B：合法清理事务的 Capability 授权路径

- 在 AdmissionGate 关闭期间，如需执行受控内部 Stream 注销，调用方必须先持有活动清理令牌 `token`，由 `WorkspaceClearBoundaryManager.issue_internal_cleanup_capability(token)` 签发冻结不可继承的 `InternalCleanupCapability`。
- `ManagedStreamRegistry.unregister_stream_authorized(stream_id, cleanup_capability=cap)` 强制回调绑定协调器的 `verify_internal_cleanup_capability(cap)`，核验：
  1. `type(cap) is InternalCleanupCapability`；
  2. 清理边界当前仍处于活动状态（`_boundary_active is True`）；
  3. `cap.coordinator_id == self.coordinator_id`、`cap.token_id == self._active_token_id`、`cap.epoch == self._active_token_epoch`；
  4. `secrets.compare_digest(cap._issuer_nonce, self._secret_nonce)` 匹配。
- 清理事务结束或 `revoke_active_boundary()` 撤销边界后，同一 `InternalCleanupCapability` 立即失效，不可复用。

### 不变量 C：非法调用零副作用

- 任何被拒绝的准入调用、伪造 Capability 调用、缺失旧接口调用或属性篡改调用，均不得修改 `_workers`、`_streams`、`_active_txs`、`_history`、`_state`，不得触发清理回调，也不得使 AdmissionGate 永久锁死。

### 不变量 D：异常 Fail-Closed 与一致性恢复

- 清理临界区内回调抛出异常时，清理 API 不被误调用，状态机按受控路径恢复至 `IDLE`，锁栈完全清空，三套 AdmissionGate 同步重新开放，且关联令牌被撤销并禁止重放。
- 若存在存活 Worker、异常退出 Worker、活动事务或缺失图捕获探针的受管 Stream，`acquire_authorization()` 或临界区准入必须 fail-closed 拒绝授权。

## 2. 组件级不变量校验映射

| 组件 | 准入闸门 | 内部清理授权 | 属性保护 | 类封闭 | 对应测试 |
|---|---|---|---|---|---|
| `ManagedWorkerRegistry` | `block_new_workers` / `WorkerAdmissionError` | N/A | `__setattr__`/`__delattr__` | `__init_subclass__` | A1, A2, A12, FI-01..03, S1, S5 |
| `ManagedStreamRegistry` | `block_stream_mutations` / `StreamAdmissionError` | `InternalCleanupCapability` + `unregister_stream_authorized` | `__setattr__`/`__delattr__` | `__init_subclass__` | A5..A8, A12, FI-04..06, FI-10, S3, S6 |
| `TransactionCoordinator` | `block_new_transactions` / `TransactionAdmissionError` | N/A | `__setattr__`/`__delattr__` + 不可变 `_history` | `__init_subclass__` | A3, A4, A12, FI-07..09, FI-12, S2, S7 |
| `CleanupStateMachine` | Owner lock + 状态迁移表 | 受控内部迁移 | `__setattr__`/`__delattr__` + 不可变 `_history` | `__init_subclass__` | A13, A14, FI-12 |
| `WorkspaceClearBoundaryManager` | 线程绑定令牌 + 精确组件类型检查 | `issue_internal_cleanup_capability` / `verify_internal_cleanup_capability` | `_PROTECTED_ATTRS` 不可变 | `__init_subclass__` | A9..A15, FI-11, FI-13, S4, S8 |
