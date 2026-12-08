# Phase 2.5.5-R3.1 安全保证范围与局限性说明（SAFETY_GUARANTEES_AND_LIMITATIONS）

本文档严格界定 R3.1 加固版安全门控的实际保证范围与客观局限，不作超出代码与测试证据的夸大承诺。

## 1. 当前实现能够实际验证的状态

1. **私有清理 API 能力**：运行时动态核验 `torch._C` 与 `_cuda_clearCublasWorkspaces` 是否存在且可调用；缺失或调用异常时明确失败，绝不静默降级为 `torch.cuda.empty_cache()`。
2. **三态 Graph Capture 检测（针对受管范围内 Stream）**：对当前 Stream 及已注册受管理 Stream 执行严格三态判定（`NOT_CAPTURING` / `CAPTURING` / `UNKNOWN`），接口缺失、抛异常或返回非严格 `bool` 时 Fail-Closed 拒绝。
3. **受管工作线程退出与边界互斥**：通过 `ManagedWorkerRegistry` 跟踪受管 Python 工作线程的注册、异常退出（`finally` 注销）与显式 `join` 状态；一旦出现超时存活（`WORKER_STILL_RUNNING`）、`join` 异常、未 `join` 或注册表状态未知/不一致，立即拒绝清理。
4. **受管事务边界**：通过 `TransactionCoordinator` 阻止在活跃事务、未知事务状态或状态检查异常时执行清理。
5. **进程内一次性授权与互斥边界**：通过 `WorkspaceClearBoundaryManager` 的独占锁、随机 nonce 校验、设备绑定、代次（epoch）校验与 TTL 过期机制，防止调用者以 `authorized_boundary=True` 绕过门控、防止令牌复用以及防止多个受管清理请求并发重叠。
6. **设备及受管 Stream 同步失败阻断**：同步失败或健康探针不可用/异常时立即拒绝，绝不吞掉异常继续执行清理。

## 2. 依赖运行时协调器约束的状态（非硬件/内核级强制隔离）

1. **边界准入控制**：阻止新工作线程与新事务进入清理边界的前提是，业务代码统一通过 `ManagedWorkerRegistry` 与 `TransactionCoordinator` 启动线程和事务。
2. **进程内令牌隔离**：Python 进程内的 `WorkspaceClearToken` 用于防止误用与无意绕过，不能防御同一 Python 解释器进程内刻意读取私有属性或反射篡改内部对象的恶意代码。

## 3. 明确无法完整观察或证明的外部边界

1. **未受管理的外部 CUDA Stream**：PyTorch Python 层无法全局枚举第三方 C++/CUDA 扩展或未注册模块私自创建的 CUDA Stream。因此 `ManagedStreamRegistry` 提供 `unmanaged_external_streams_possible` 标志——只要系统无法排除外部 Stream 的存在，适配器就必须直接拒绝执行清理，而不是假设外部 Stream 静止。
2. **第三方库创建的隐藏工作线程**：`ManagedWorkerRegistry` 仅覆盖通过该注册表启动的 Python 工作线程，无法识别 PyTorch C++ 内部线程池、NCCL 通信线程、DataLoader 子进程外部线程或第三方 C++ 扩展私自拉起的线程。
3. **未接入协调器的其他组件 CUDA 提交**：若进程中存在不经过本协调器直接向 GPU 提交 kernel 的独立组件，本适配器无法自动感知其并发操作。
4. **Graph Capture 检测的实际覆盖范围**：`torch.cuda.is_current_stream_capturing()` 仅反映当前 Stream 的捕获状态，不能代表设备上全部 CUDA Stream；即便结合 `ManagedStreamRegistry`，其覆盖上限仍限于已注册的受管理 Stream。
5. **`torch.cuda.synchronize(device)` 的保证范围**：同步成功仅证明同步时刻前该设备队列已清空且未触发异步 CUDA 错误；若同步后、清理前存在未受管线程再次提交 kernel，同步本身无法阻止该并发。

## 4. 私有 API 兼容性与未认证场景

- **私有接口风险**：`torch._C._cuda_clearCublasWorkspaces()` 属于 PyTorch 内部私有接口，跨版本升级时存在更名、签名变化或移除风险，不能假设未来版本持续兼容。
- **尚未认证的场景**：
  - 真实多 Stream 并发训练；
  - 真实 CUDA Graph 捕获/重放工作流；
  - 真实多线程并发 CUDA 训练；
  - DDP / FSDP / DeepSpeed 分布式多卡训练；
  - 长时多任务持续学习正式训练（M1–M5）。
- **结论边界**：本阶段状态 `PASS_R3_1_CPU_SAFETY_GATES` 仅表示 CPU 安全门控逻辑与异常/故障注入路径通过验证，**不代表真实 CUDA 安全认证，也不代表正式生产环境集成获批**。在任何超出上述可验证边界的场景下，适配器设计原则均为直接拒绝执行。
