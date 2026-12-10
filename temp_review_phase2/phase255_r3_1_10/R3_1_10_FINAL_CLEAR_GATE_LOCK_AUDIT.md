# Phase 2.5.5-R3.1.10 最终清理门控真实锁行为法证审计（Task C）

## 1. 逐项调用路径法证结果

审查 `cleanup_state_machine.py`、`workspace_clear_authorization.py`、`workspace_clear_adapter.py` 与 `additional_audit_scripts.py` 后确认：

1. **最终门控入口持有锁**：调用方持续持有 Level 1 `BoundaryManager._coord_lock`（第 1 项检查 `self._coord_lock.is_held_by_current_thread()`）。
2. **`self.state_machine.is_corrupted` 获取锁**：获取 Level 2 `CleanupStateMachine._lock`（`cleanup_state_machine.py:371`，合法 `L1 -> L2`）。
3. **`self.state_machine.state` 获取锁**：获取 Level 2 `CleanupStateMachine._lock`（`cleanup_state_machine.py:365`，合法 `L1 -> L2`）。有效路径共计 **2 次** Level 2 锁获取；拒绝分支日志格式化会额外读 1 次 `state`。
4. **其他内部方法**：`_require_initialized`、`secrets.compare_digest`、`threading.get_ident`、`time.monotonic` 均不获取任何锁。
5. **用户回调**：0 个。
6. **I/O 操作**：0 个。
7. **长耗时等待操作**：0 个（Level 2 状态机锁仅保护内存字段读/写，无阻塞等待）。
8. **最后一条 `time.monotonic()` 检查位置**：`verify_final_clear_authorization_unlocked()` 内部最后判定步（函数相对行号 47），严格位于全部 2 次 Level 2 状态机锁读取（相对行号 43）**之后**。
9. **最终 TTL 检查到 `clear_fn()` 之间的操作**：仅返回结果字典、写入 `step_audit`、判断 `final_auth["valid"]`、记录 `time.perf_counter()`，随后立即调用 `clear_fn()`；中间 **0 次锁获取、0 次 I/O、0 次外部回调、0 次同步等待**。
10. **锁顺序不变量**：严格保持 `L1 -> L2`，0 次反向锁序（`L2 -> L1`），0 次同级嵌套（`L2 -> L2`）。

## 2. 方案一 vs 方案二对比与明确选择

- **方案一（保留合法 `L1 -> L2` 状态机读锁 + 修正文档 + 升级测试与静态审计）**：**已采纳**。
  - 安全性优势：完整保留 `CleanupStateMachine` 封装边界与内部 `_lock` 不变量，不暴露/直读私有字段 `_state`/`_corrupted`，避免未来维护者在无锁读路径引入数据竞争或绕过 `is_corrupted` 检查；且两次 Level 2 读均发生在 `time.monotonic()` 之前，对最终 TTL 线性化点无任何削弱。
- **方案二（在 L1 持有期间无锁直读 `_state`/`_corrupted`）**：**不采纳**。
  - 尽管当前生产写入受 L1 保护，但为了满足不准确的“字面零锁”表述而穿透状态机内部私有字段会削弱封装与审计边界，不符合最小化安全修改原则。

## 3. 静态与运行时双重证明

- **静态 AST 审计**（`artifacts/FINAL_CLEAR_GATE_LOCK_AUDIT.json`）：
  - `level1_lock_verified_held = True`
  - `valid_path_level2_lock_count = 2`
  - `all_level2_reads_strictly_before_final_ttl = True`
  - `reverse_lock_acquisitions = []`
  - `extra_lock_acquisitions = []`
  - `io_calls = []`
  - `external_callbacks = []`
  - `post_gate_to_clear_fn_blocking_ops = []`
  - `docstring_false_zero_lock_claim_present = False`
- **运行时实证**（`tests/test_clear_api_ttl_guard.py::test_c1_final_clear_gate_real_lock_count_and_l1_to_l2_order`）：插桩 `OrderedRLock.acquire` 与 `time.monotonic`，实测门控内恰发生 2 次 `CleanupStateMachine._lock`（Level 2）获取，每次获取前线程锁栈均为 `[1]`，且唯一 1 次 `time.monotonic()` 位于所有锁获取之后。
