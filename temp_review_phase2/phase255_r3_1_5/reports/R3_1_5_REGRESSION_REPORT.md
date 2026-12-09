# Phase 2.5.5-R3.1.5 回归验证报告

## 1. 历史目录与保护边界只读核验

- 所有新增与修改严格限定在 `temp_review_phase2/phase255_r3_1_5/` 内。
- 历史目录 `phase253_r1/` 至 `phase255_r3_1_4/` 零修改；`main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）与生产脚本 `train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`）零修改。

## 2. 跨版本回归执行汇总（25/25 PASS，`logs/r314_regression.log`）

将 `diagnostics` 包锁定指向 `phase255_r3_1_5/diagnostics/` 后执行跨版本回归：

| 回归套件 | 来源阶段 | 用例数 | 结果 |
| :--- | :--- | :---: | :---: |
| `test_r314_owner_lock_regression.py` | R3.1.5 | 3 | 3/3 PASS |
| `test_r314_boundary_reference_regression.py` | R3.1.5 | 3 | 3/3 PASS |
| `test_boundary_manager_reference_immutability.py` | R3.1.4 | 4 | 4/4 PASS |
| `test_ordered_rlock_strict_lifo.py` | R3.1.3 | 6 | 6/6 PASS |
| `test_concurrent_cleanup_state_isolation.py` | R3.1.2 | 4 | 4/4 PASS |
| `test_lock_order_and_deadlock_r312.py` | R3.1.2 | 5 | 5/5 PASS |
| 合计 | R3.1.2–R3.1.5 | 25 | 25/25 PASS |

## 3. 预期语义收紧说明

R3.1.2–R3.1.4 中直接调用 `inject_state_for_test()` 或依赖非法迁移自动改写状态为 `ABORTED` 的旧用例已因 R3.1.5 安全语义收紧（移除测试注入接口、非法迁移零状态/历史改动）而被 R3.1.5 新攻击与原子性测试套件全面取代。
