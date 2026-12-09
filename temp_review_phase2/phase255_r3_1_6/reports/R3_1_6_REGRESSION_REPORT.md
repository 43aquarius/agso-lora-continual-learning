# Phase 2.5.5-R3.1.6 历史安全能力回归报告

## 1. 回归覆盖范围

本阶段在移除全部 12 处生产测试后门与 6 处布尔准入绕过参数的同时，完整回归了 R3.1.5、R3.1.4、OrderedRLock 与清理事务核心安全能力，确认历史安全边界零回退。

## 2. 分阶段回归结果

### 2.1 R3.1.5 状态机安全回归（`logs/r315_regression.log`）

- 生产 `CleanupStateMachine` 不存在 `inject_state_for_test()` 或任意外部状态写入入口。
- `_state` 仅通过合法状态迁移表更新；非法迁移严格 fail-closed。
- `_history` 为不可变元组，`history()` 返回只读副本，禁止外部篡改。
- `_corrupted` 状态受控保护，普通属性赋值与删除均抛出 `AttributeError`。
- 并发状态与边界操作下状态机始终与历史记录保持一致。

### 2.2 R3.1.4 Owner Lock 与 BoundaryManager 引用保护回归（`logs/r314_regression.log`）

- 生产 `CleanupStateMachine` 在构造期严格绑定 `owner_lock=BoundaryManager._coord_lock`，缺少 `owner_lock` 直接拒绝。
- 延迟绑定接口不存在；`owner_lock`、`_coord_lock`、`_state_machine`、`state_machine`、`worker_registry`、`stream_registry`、`tx_coordinator` 全部不可替换或删除。
- standalone/production 模式隔离完好，生产 `BoundaryManager` 拒绝 standalone 测试状态机。

### 2.3 OrderedRLock 锁序与原子性回归（`logs/r314_regression.log`）

- 严格 LIFO 释放顺序校验与递归重入正常。
- 逆序释放与跨线程释放均被拒绝。
- 异常发生时锁栈保持原子清理，全部 36 项测试结束后锁栈均为空。

### 2.4 清理事务核心能力回归（`logs/r314_regression.log`, `logs/fault_injection_r316.log`, `logs/concurrency_stress_r316.log`）

- 令牌校验、撤销、线程绑定与防重放全部通过。
- AdmissionGate 关闭、Worker join 超时、Stream 捕获探针缺失与活动事务阻断全部 fail-closed。
- 清理回调异常恢复与跨组件并发竞争全部通过（FI 13/13 PASS，并发 8/8 PASS）。

## 3. 历史目录保护核验

- 历史阶段目录 `phase253_r1/` 至 `phase255_r3_1_5/` 零修改。
- 正式训练脚本 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 零修改。
- `main` 分支保持 `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` 不变。
