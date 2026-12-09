# Phase 2.5.5-R3.1.3 回归报告

## 1. Section 5 全部 10 项回归不变量逐条核验

在 R3.1.3 的 `diagnostics/` 副本上执行了 `tests/test_r312_regression_on_r313.py`（9 项确定性用例覆盖全部 10 项要求，**9/9 PASS**）以及完整的 R3.1.2 原始测试套件（23 项单元与死锁测试 + 27 项故障注入 FI-01..FI-27 + 3 组 × 1000 次并发压测，**全部 100% PASS**），原始完整输出见 `logs/r312_regression_on_r313.log`。

| 编号 | 回归项 | 对应验证 | 结果 |
| :--- | :--- | :--- | :--- |
| Reg-01 | 锁超时失败线程不能修改他线程共享状态机 | `test_01_lock_timeout_thread_cannot_mutate_shared_state_machine` + R3.1.2 FI-19/20/21/27 + Group 3 压测 | **PASS** |
| Reg-02 | 协调锁所有权检查持续有效 | `test_02_coord_lock_ownership_check_still_active` + R3.1.2 `test_state_machine_coordinator_ownership.py` | **PASS** |
| Reg-03 | 非法状态迁移必须可靠失败 | `test_03_and_04_illegal_transition_fails_and_blocks_clear_fn` + R3.1.2 `test_invalid_state_transition_blocks_clear.py` | **PASS** |
| Reg-04 | 非法迁移不得继续触发 `clear_fn()` | `clear_api_call_count == 0`（全部异常/损坏状态测试一致验证） | **PASS** |
| Reg-05 | 清理 API 授权验证与调用边界正确 | `test_05_unauthorized_token_refused_with_zero_clear_calls` + R3.1.2 FI-04/05 | **PASS** |
| Reg-06 | Worker 未完成退出时不得误判 `all_joined` | `test_06_unjoined_running_worker_blocks_authorization_not_all_joined` + R3.1.2 FI-09/10 | **PASS** |
| Reg-07 | BoundaryManager / Worker / Transaction 锁序约束有效 | `test_07_boundary_worker_tx_lock_order_enforced` + R3.1.2 `test_lock_order_and_deadlock_r312.py` | **PASS** |
| Reg-08 | 事务异常路径无锁状态残留 | `test_08_transaction_exception_path_leaves_no_lock_residue` | **PASS** |
| Reg-09 | 清理操作重复调用不破坏状态 | `test_09_repeated_clear_calls_do_not_corrupt_state` | **PASS** |
| Reg-10 | FI-15 统计口径保持分离（调用次数 vs 成功次数） | `test_10_fi15_call_count_and_success_count_strictly_separated`（`call_count=1, succeeded_count=0`）+ R3.1.2 FI-15 | **PASS** |

## 2. 额外发现与历史目录零修改核验

- 本轮回归期间未在 R3.1.2 原有并发隔离路径发现新的回退或未修复缺陷。
- 历史目录 `phase253_r1/cpu_prototype/`、`phase255/`、`phase255_r1/`、`phase255_r2/`、`phase255_r3/`、`phase255_r3_1/`、`phase255_r3_1_1/`、`phase255_r3_1_2/` 以及正式训练脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 均保持零修改。
