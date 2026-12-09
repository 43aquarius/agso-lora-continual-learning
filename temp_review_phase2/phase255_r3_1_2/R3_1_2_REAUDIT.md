# Phase 2.5.5-R3.1.2 复审报告（R3.1.1 缺陷复现与 12 项逐条审计）

## 1. R3.1.1 并发状态机缺陷的确定性复现

在不对历史目录 `temp_review_phase2/phase255_r3_1_1/` 做任何修改的前提下，我们使用只读加载的双线程确定性复现脚本对 R3.1.1 进行了实测，完整轨迹归档于 `logs/r311_bug_reproduction.log`。

### 复现步骤与实测证据

1. 线程 A 获取有效授权并进入 `cleanup_critical_section()`，此时共享状态机处于 `CRITICAL_SECTION`，线程 A 持有 `_coord_lock`。
2. 线程 B 在线程 A 停留在临界区内时，使用 20ms 锁超时调用 `safe_clear_cublas_workspaces_v3(..., lock_timeout=0.02)`。
3. 线程 B 获取 `_coord_lock` 超时失败，返回 `REFUSED_LOCK_TIMEOUT`，但 R3.1.1 的 `cleanup_critical_section()` 仍在未持锁的情况下调用了 `state_machine.abort()` 与 `reset_to_idle()`，导致共享状态机在线程 B 退出时变为 `IDLE`（`state_after=IDLE`）。
4. 线程 A 在临界区内恢复执行，读取到的共享状态已从 `CRITICAL_SECTION` 被篡改为 `IDLE`（`a_observed_state_while_inside_cs_after_b_timeout: ["IDLE"]`）。
5. 线程 A 随后执行 `state_machine.transition(CLEARING)`，触发 `illegal_transition:IDLE->CLEARING:invoke_clear_api`，但由于 R3.1.1 未检查返回值且未拦截异常状态，线程 A **仍然执行了 `clear_fn()`**，实测 `clear_api_call_count == 1`，并返回了 `PASS_WORKSPACE_CLEARED`（`executed=True, succeeded=True`），随后退出时再次触发 `illegal_transition:ABORTED->COMPLETED:clear_completed`。

该复现 100% 证实了 R3.1.1 中“锁超时无锁篡改 + 未校验状态迁移即放行清理 API”的复合并发漏洞。

## 2. Section 9 全部 12 项逐条审计结论

下表按统一分类口径（**Confirmed Bug / Potential Bug / Test Coverage Gap / Design Limitation / No Issue Found**）逐项给出审计结论、根因定位与 R3.1.2 处置状态。

| 编号 | 审计项 | 分类 | 根因与证据 | R3.1.2 处置 |
| :--- | :--- | :--- | :--- | :--- |
| Audit-01 | 锁超时路径未持 `_coord_lock` 直接修改共享状态机 | **Confirmed Bug** | R3.1.1 `workspace_clear_authorization.py:396-399` 在 `_coord_lock.acquire(timeout=to)` 返回 `False` 后直接调用 `abort()`/`reset_to_idle()`，已被 `logs/r311_bug_reproduction.log` 复现。 | **已修复**：锁超时路径禁止触碰任何共享状态、状态机、Token 或闸门，并由 `test_state_machine_lock_timeout_isolation.py` 与 FI-19/20/21/27 覆盖。 |
| Audit-02 | `CleanupStateMachine` 缺乏 Coordinator 持有权强制校验 | **Confirmed Bug** | R3.1.1 `cleanup_state_machine.py:143-185` 允许任意线程绕过 `_coord_lock` 直接调用 `transition`/`abort`/`reset_to_idle`。 | **已修复**：引入 `owner_lock` 绑定与 `StateMachineOwnershipError`；生产模式（`standalone_test_mode=False`）下未持 `_coord_lock` 的任何状态写操作均立即拒绝并抛错。 |
| Audit-03 | `transition()` 返回值未检查导致 `ABORTED`/`IDLE`/`UNKNOWN` 状态仍执行 `clear_fn()` | **Confirmed Bug** | R3.1.1 `workspace_clear_adapter.py:211` 与 `workspace_clear_authorization.py:257,309,451-453` 忽略了 `transition()` 返回 `False` 的情况，导致非法状态下仍调用清理 API。 | **已修复**：关键路径全面改用 `transition_or_raise()` + `assert_state_is(CleanupState.CLEARING)`，任何非法/损坏状态均 Fail-Closed 阻断，确保 `clear_api_call_count == 0`。 |
| Audit-04 | 同线程重入 `cleanup_critical_section` 或外来/伪造 Token 在 `finally` 中破坏活跃上下文 | **Confirmed Bug** | R3.1.1 `workspace_clear_authorization.py:404-405,461-467` 未追踪本次调用是否真正拥有活跃生命周期（`owns_active_lifecycle`），导致重入或外来 Token 的 `finally` 误拆外层 `_in_critical_section`、Token 与闸门。 | **已修复**：引入 `owns_active_lifecycle` 与 `acquired_lock` 精确归属标记；重入返回 `REFUSED_REENTRANT_CLEAR` 且零副作用；外来/伪造 Token 绝不破坏他线程边界。 |
| Audit-05 | 未校验持有权即调用 `revoke_active_boundary` 误伤他线程有效边界 | **Confirmed Bug** | R3.1.1 `workspace_clear_adapter.py:145-146,162` 在尚未确认调用者持有活跃 Token 前即调用全局撤销逻辑。 | **已修复**：新增 `revoke_token_if_active(token)`，仅当 `token` 确实等于当前活跃 Token 时才执行撤销；由 `test_concurrent_cleanup_state_isolation.py` 与 FI-25 覆盖。 |
| Audit-06 | FI-15 报告将“API 被调用但抛出异常”误记为 `0 (failed)` | **Confirmed Bug** | R3.1.1 `TEST_MATRIX.md` 将 FI-15 记为 `0 (failed)`，但 `FakeCudaHarnessV3._clear_impl` 实际在抛异常前将 `clear_api_call_count` 递增至 `1`。 | **已修复**：适配器与测试严格区分 `clear_api_call_count`（是否调用，FI-15 为 `1`）与 `clear_api_succeeded_count`（是否成功，FI-15 为 `0`），并显式输出 `clear_api_invoked=True, succeeded=False`。 |
| Audit-07 | `OrderedRLock.release()` 在非持有线程误调用时的状态栈保护 | **Potential Bug** | 若异常路径错误调用未持有的 `OrderedRLock.release()`，需保证线程本地锁栈不会被破坏且锁仍可正常使用。 | **已加固**：`OrderedRLock.release()` 在释放底层锁前校验当前线程栈顶归属，不匹配时抛出 `RuntimeError` 且不污染锁栈（由 `test_lock_order_and_deadlock_r312.py::test_05` 验证）。 |
| Audit-08 | `ManagedStreamRegistry` 快照期间并发注册/注销的版本号一致性 | **Potential Bug** | 在流图捕获检查或同步迭代期间，若底层流集合被并发修改，仅凭快照可能出现状态滞后。 | **已加固**：在 `inspect_all_streams_graph_capture` 与 `synchronize_managed_streams` 中增加快照前后 `version` 一致性核验，版本漂移时 fail-closed 拒绝。 |
| Audit-09 | 锁超时高碰撞率下的压测覆盖不足 | **Test Coverage Gap** | R3.1.1 仅有一组 1000 次常规并发压测，未覆盖高频 `REFUSED_LOCK_TIMEOUT` 竞争与未授权状态机干扰并发混合场景。 | **已补齐**：新增 3 组 × 1000 次压测（Group 1 基础并发、Group 2 状态机竞争含 1000 次未授权干扰、Group 3 锁超时竞争实测触发 3,930 次真实 `REFUSED_LOCK_TIMEOUT` 碰撞且零状态损坏）。 |
| Audit-10 | 仅针对单个损坏状态（如 `UNKNOWN`）的测试未覆盖全部非 `CLEARING` 异常态 | **Test Coverage Gap** | R3.1.1 缺少对 `IDLE`/`VALIDATING`/`ABORTED`/`COMPLETED`/`UNKNOWN`/空字符串/非枚举损坏值的全量拦截测试。 | **已补齐**：`test_invalid_state_transition_blocks_clear.py` 与 FI-22/23/24 系统覆盖上述全部异常状态，均验证 `clear_api_call_count == 0`。 |
| Audit-11 | 进程内 Python 模拟无法观测非托管 C++/CUDA 第三方库隐藏流与进程级崩溃 | **Design Limitation** | `FakeCudaHarnessV3` 仅模拟 Python 托管对象与锁序逻辑；无法检测绕过 `ManagedStreamRegistry` 的原生 C++ 线程/cuBLAS 句柄/NCCL/DDP 内部流。 | **明确边界**：在 `SAFETY_GUARANTEES_AND_LIMITATIONS.md` 与最终报告中如实披露，绝不宣称生产 GPU 或多进程安全。 |
| Audit-12 | 2 级锁层级（Level 1 `_coord_lock` -> Level 2 四个互不嵌套叶子锁）的基础无环性 | **No Issue Found** | R3.1.1 建立的 `Level 1 -> Level 2` 严格偏序无环设计本身无死锁缺陷，且 Level 2 叶子锁之间严格禁止互相嵌套。 | **已保持并复验**：`CleanupStateMachine._lock` 维持 Level 2 叶子锁定位，R3.1.2 新增 5 项独立锁序与死锁测试全部通过。 |
