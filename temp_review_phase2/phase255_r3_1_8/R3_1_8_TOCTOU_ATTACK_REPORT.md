# Phase 2.5.5-R3.1.8 TOCTOU 竞态与 24 项 Capability 攻击报告

## 1. 任务 B：C3-01 撤销竞争测试纠正对比

- **R3.1.7 原始缺口**：`test_c3_01_revoke_vs_stream_unregister_strict_linearization` 中注销线程未进入 `cleanup_critical_section()`，仅在临界区外并发调用 `unregister_stream_authorized()`，导致无论撤销是否先执行注销均必然被拒，未能覆盖真实临界区内的授权竞争。
- **R3.1.8 纠正方案**（`tests/test_capability_toctou.py`，9/9 PASS，见 `logs/02_revocation_linearization.log`）：
  - `test_b1_01_revocation_first_linearization_blocks_unregister_and_preserves_stream`：撤销线程先持有 Level 1 `_coord_lock` 并暂停，清理线程尝试进入临界区并注销；验证无法绕过，撤销完成后注销被拒、流完好。
  - `test_b1_02_cleanup_first_linearization_inside_real_cs_blocks_revocation_until_exit`：清理线程进入真实 `cleanup_critical_section()` 持有 Level 1 `_coord_lock`，撤销线程阻塞直至临界区完成原子流注销并退出。
  - `test_b1_03_simultaneous_barrier_race_real_cs_vs_revocation_both_linearizations`：12 次 Barrier 同步竞争 + 2 次确定性双向顺序触发，验证两种合法线性化结果均覆盖，零半删除、零重复删除、零越权删除。
  - `test_b1_04_critical_section_exception_exit_racing_with_revocation`：临界区内确定同步点抛出异常并与撤销并发竞争，验证令牌消费、Capability 失效、状态机复位 `IDLE` 与流一致性。
  - 完整保留 `test_b2_01` 至 `test_b2_05` 五项历史回归并以准确语义命名。

## 2. 任务 C：24 项 Capability 原子授权攻击实测矩阵（`logs/03_capability_attacks_24.log`）

全部 24 项攻击均在断言预期异常/拒绝的同时，严格检查流存在性、流版本号、边界状态、三路门控与状态机 `IDLE` 一致性（24/24 PASS）：

| 编号 | 攻击场景 | 测试方法 | 预期拒绝 | 后置状态一致性 | 实测结果 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| ATK-01 | Use Capability outside critical section | `test_atk_01_use_capability_outside_critical_section` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-02 | Use Capability outside CS while holding _coord_lock | `test_atk_02_use_capability_outside_cs_while_holding_coord_lock` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-03 | Forged InternalCleanupCapability object | `test_atk_03_forged_capability_object` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-04 | Wrong _issuer_nonce | `test_atk_04_wrong_nonce` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-05 | Wrong epoch | `test_atk_05_wrong_epoch` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-06 | Wrong token_id | `test_atk_06_wrong_token_id` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-07 | Wrong coordinator_id | `test_atk_07_wrong_coordinator_id` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-08 | Cross-thread replay | `test_atk_08_cross_thread_replay` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-09 | Replay after critical section exit | `test_atk_09_replay_after_critical_section_exit` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-10 | Replay after revocation | `test_atk_10_replay_after_revocation` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-11 | Replay after TTL expiry inside CS (Option 2) | `test_atk_11_replay_after_ttl_expiry` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-12 | Old Capability replayed in new transaction | `test_atk_12_old_capability_used_in_new_transaction` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-13 | Concurrent double unregister | `test_atk_13_concurrent_double_unregister` | `StreamAdmissionError (foreign) / False (idempotent owner)` | 状态一致已断言 | **PASS** |
| ATK-14 | Direct call to _atomic_unregister_under_coordinator_lock | `test_atk_14_direct_call_internal_atomic_unregister` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-15 | Forge _atomic_unregister_active | `test_atk_15_forge_atomic_unregister_active` | `AttributeError` | 状态一致已断言 | **PASS** |
| ATK-16 | Forge _in_critical_section | `test_atk_16_forge_in_critical_section` | `AttributeError + StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-17 | Replace _coordinator on StreamRegistry | `test_atk_17_replace_coordinator_on_stream_registry` | `AttributeError + StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-18 | Replace stream_registry on BoundaryManager | `test_atk_18_replace_stream_registry_on_boundary_manager` | `AttributeError` | 状态一致已断言 | **PASS** |
| ATK-19 | Modify protected authorization attributes | `test_atk_19_modify_protected_object_attributes` | `AttributeError` | 状态一致已断言 | **PASS** |
| ATK-20 | Delete protected authorization attributes | `test_atk_20_delete_protected_object_attributes` | `AttributeError` | 状态一致已断言 | **PASS** |
| ATK-21 | Subclass override/inheritance bypass | `test_atk_21_subclass_override_bypass` | `TypeError` | 状态一致已断言 | **PASS** |
| ATK-22 | Object alias and duck-typing bypass | `test_atk_22_object_alias_and_duck_typing_bypass` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
| ATK-23 | Lock holder state forgery | `test_atk_23_lock_holder_state_forgery` | `AttributeError` | 状态一致已断言 | **PASS** |
| ATK-24 | Dynamic attribute injection bypass | `test_atk_24_dynamic_attribute_injection_bypass` | `StreamAdmissionError` | 状态一致已断言 | **PASS** |
