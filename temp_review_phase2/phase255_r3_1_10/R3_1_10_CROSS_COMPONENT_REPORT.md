# Phase 2.5.5-R3.1.10 跨组件安全回归报告（Task E）

## 覆盖的 10 个核心组件

1. `CleanupStateMachine`
2. `TransactionCoordinator`
3. `ManagedWorkerRegistry`
4. `ManagedStreamRegistry`
5. `WorkspaceClearBoundaryManager`
6. `WorkspaceClearAuthorization`（`WorkspaceClearToken` / 授权门控）
7. `WorkspaceClearAdapter`（`safe_clear_cublas_workspaces_v3` / `run_guarded_worker_and_clear_v3`）
8. `OrderedRLock`
9. `AdmissionGate`（三域准入闸门）
10. `InternalCleanupCapability`

## 回归验证矩阵

- 跨组件回归套件（`tests/test_cross_component_regression.py`）：**11/11 PASS**
- 24 项能力攻击与伪造测试（`tests/test_capability_attacks_24.py`）：**24/24 PASS**
- TTL 语义套件（`tests/test_capability_ttl_semantics.py`）：**10/10 PASS**
- TOCTOU 与撤销竞态套件（`tests/test_capability_toctou.py`）：**9/9 PASS**
- 涵盖 Token/Capability/TTL 生命周期、清理 API 最终门控、Stream 锁等待竞态、撤销与注销竞争、锁超时、非法状态转换、Worker 未退出、Stream 同步失败、Graph Capture `UNKNOWN`、CUDA 健康检查失败、清理 API 异常、AdmissionGate 解封、线程退出与锁栈清空全部场景，全部通过。
