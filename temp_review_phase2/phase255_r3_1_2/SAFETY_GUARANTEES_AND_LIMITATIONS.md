# Phase 2.5.5-R3.1.2 安全保证与边界局限声明

## 1. 本阶段在 CPU 模拟边界内已验证的安全保证

在 `FakeCudaHarnessV3` 与托管注册表（`ManagedWorkerRegistry`、`ManagedStreamRegistry`、`TransactionCoordinator`）约束下，R3.1.2 已通过确定性单测、27 项故障注入与 3×1000 次并发压测验证以下不变量：

1. **状态机单写者并发隔离**：生产模式下 `CleanupStateMachine` 严格绑定至 `WorkspaceClearBoundaryManager._coord_lock`（Level 1），任何未持该锁的写操作均抛出 `StateMachineOwnershipError`。
2. **锁超时与非持有者零副作用**：并发线程在获取 `_coord_lock` 超时（`REFUSED_LOCK_TIMEOUT`）、同线程重入（`REFUSED_REENTRANT_CLEAR`）或携带伪造/过期/外来 Token（`REFUSED_UNAUTHORIZED`）时，绝不修改共享状态机、`_in_critical_section`、活跃 Token 或准入闸门。
3. **非法/损坏状态 Fail-Closed 阻断**：在 `IDLE`、`VALIDATING`、`ABORTED`、`COMPLETED`、`UNKNOWN` 或非法损坏状态下尝试执行清理，均在调用 `clear_fn()` 之前被 `transition_state_or_raise()` 与 `assert_state_is(CLEARING)` 阻断，确保 `clear_api_call_count == 0`。
4. **单并发清理与状态收尾一致性**：3 组共 3000 次并发压测（含 3,930 次真实锁超时碰撞与 1,000 次未授权状态机干扰）中，`max_observed_clear_concurrency == 1`、`illegal_transitions == 0`，全部运行结束后状态机归位 `IDLE`，所有线程退出、所有锁释放、所有闸门解除阻塞。
5. **调用与成功精确记账**：当 `clear_fn()` 抛出异常时（如 FI-15），明确记录 `clear_api_call_count == 1`（已调用）与 `clear_api_succeeded_count == 0`（执行失败），不再混淆为 `0 (failed)`。

## 2. 明确局限性与不覆盖范围（严禁过度宣称）

`PASS_R3_1_2_CPU_STATE_MACHINE_CONCURRENCY` **严格限定于 CPU 模拟并发语义层**，以下场景**尚未验证且不在本阶段认证范围内**：

1. **真实 GPU / CUDA 运行时语义**：本阶段未调用真实 `torch._C._cuda_clearCublasWorkspaces()`、真实 CUDA Graph Capture、真实 cuBLAS/cuBLASLt 句柄或真实多流同步。
2. **非托管第三方 C++/CUDA 库流与后台线程**：若 PyTorch 扩展、NCCL、cuDNN、FlashAttention、BitsAndBytes 或 C++ 线程池在未经过 `ManagedStreamRegistry` / `ManagedWorkerRegistry` 的情况下私自发射 CUDA kernel，Python 层注册表无法观测。
3. **多进程 / 分布式训练（DDP / FSDP / DeepSpeed）**：本阶段仅覆盖单进程多线程协调逻辑，未涵盖跨进程同步、分布式通信集合（AllReduce/AllGather）与多卡 CUDA Context 交互。
4. **进程硬崩溃与异步信号（`SIGKILL` / `SIGSEGV` / CUDA sticky error）**：若清理期间发生进程级硬终止或不可恢复的 CUDA 设备错误，Python `finally` 块不会执行。
5. **仓库治理限制**：GitHub 远端 `main` 分支当前保护状态为 `protected=False`，仓库保护边界依靠流程纪律与提交前/提交后双重校验保障，不能宣称已启用远端强制 Branch Protection。
