# Phase 2.5.5-R3.1.3 测试矩阵

所有测试在无 GPU 的纯 CPU 环境下运行，固定随机种子 `20261208`，各套件独立统计，不做重叠累加。

## 1. R3.1.3 新增测试与压力套件总览

| 套件 | 文件 / 命令 | 规模 / 参数 | 实测结果 | 原始日志 |
| :--- | :--- | :--- | :--- | :--- |
| Owner Lock 攻击测试（A–G + 冒烟） | `tests/test_owner_lock_immutability_attacks.py` | 8 项确定性用例 | **8/8 PASS**（0.007s） | `logs/owner_lock_attacks.log` |
| OrderedRLock 严格 LIFO 测试（A–F） | `tests/test_ordered_rlock_strict_lifo.py` | 6 项确定性用例（含 8 线程压测） | **6/6 PASS**（0.077s） | `logs/ordered_rlock_lifo.log` |
| Section 5 显式回归测试（项 1–10） | `tests/test_r312_regression_on_r313.py` | 9 项确定性用例 | **9/9 PASS**（0.047s） | `logs/r312_regression_on_r313.log` |
| R3.1.3 全量 unittest discover（去重） | `python3 -m unittest discover -s tests -p "test_*.py" -v` | **23 项**（注：环境未装 `pytest`） | **23/23 PASS**（0.128s） | `logs/pytest_full.log` |
| R3.1.3 故障注入套件（Section 6.4） | `tests/run_fault_injections_r313.py` | 10 项（`R313-FI-01..10`） | **10/10 PASS** | `logs/fault_injection_r313.log` |
| 6.1 绑定竞争压测 | `tests/run_concurrency_and_attack_stress_r313.py` | 16 线程 × 100 轮（超时 10s） | **PASS**（0.235s，100 胜 / 1500 拒） | `logs/concurrency_stress_r313.log` |
| 6.2 锁顺序压力测试 | `tests/run_concurrency_and_attack_stress_r313.py` | 8 线程 × 1000 轮 = 8,000 次（超时 30s） | **PASS**（0.114s，3,973 次非 LIFO 拦截 / 2,048 次逆序拦截） | `logs/concurrency_stress_r313.log` |
| 6.3 状态机并发压测 | `tests/run_concurrency_and_attack_stress_r313.py` | 8 线程 × 1000 轮 = 8,000 次（超时 60s） | **PASS**（0.390s，933 次清理 / 1,687 次重绑拦截 / 1,566 次所有权拦截 / 191 次锁超时） | `logs/concurrency_stress_r313.log` |

## 2. R3.1.2 全量回归执行于 R3.1.3 诊断模块

| 回归套件 | 来源目录 | 规模 | 实测结果 | 原始日志 |
| :--- | :--- | :--- | :--- | :--- |
| R3.1.2 全量单元与死锁测试 | `phase255_r3_1_2/tests/test_*.py` | 23 项 | **23/23 PASS**（1.133s） | `logs/r312_regression_on_r313.log` |
| R3.1.2 全量故障注入套件 | `phase255_r3_1_2/tests/run_fault_injections_r312.py` | 27 项（FI-01..FI-27） | **27/27 PASS** | `logs/r312_regression_on_r313.log` |
| R3.1.2 全量 3×1000 并发压测 | `phase255_r3_1_2/tests/run_concurrency_stress_r312.py` | 3 组 × 1000 次 | **3/3 PASS** | `logs/r312_regression_on_r313.log` |

## 3. 失败案例记录

- 在开发初版自测中，`test_attack_e_production_mode_downgrade_and_subclass_blocked` 捕获到 `_PROTECTED_ATTRS` 漏列别名 `"standalone_test_mode"`（仅列了 `"_standalone_test_mode"` 与 `"is_standalone_test_mode"`）；已立即补齐至 `_PROTECTED_ATTRS` 并全量复跑通过。
- 最终交付版本所有上述测试套件均 **0 FAIL / 0 ERROR**。
