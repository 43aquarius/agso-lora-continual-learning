# Phase 2.5.5-R3.1.3 局限性与未覆盖风险声明

## 1. 明确范围界定

本阶段验证全部为 **CPU-only 模拟与并发安全审计**，**不等同于**真实 GPU/CUDA 运行时认证：

- 代码实现通过：**PASS**
- CPU 单元测试与攻击测试通过：**PASS**
- CPU 并发压力测试通过：**PASS**
- CPU 故障注入测试通过：**PASS**
- 真实 CUDA 安全认证：**未完成（NOT COMPLETED）**

## 2. 尚未覆盖的风险与技术边界

1. **Python 底层反射绕过（`object.__setattr__` / `gc` / `ctypes`）**：
   - Python 语言层面无法完全阻止拥有进程内任意代码执行权限的调用方直接调用 `object.__setattr__(sm, "_owner_lock", ...)` 或修改底层 C 对象内存。R3.1.3 的不可变防护针对的是常规 API、属性赋值、属性删除、子类覆写与并发竞态，而非不可信恶意插件沙箱。
2. **真实 CUDA 运行时与非托管 C++/CUDA 流**：
   - 本阶段未使用 NVIDIA GPU，未调用真实 `torch._C._cuda_clearCublasWorkspaces()`，无法观测绕过 `ManagedStreamRegistry` / `ManagedWorkerRegistry` 的原生 C++ 线程、cuBLAS/cuBLASLt 内部句柄、cuDNN 或 NCCL 隐式流。
3. **多进程与分布式训练（DDP / FSDP / DeepSpeed）**：
   - `OrderedRLock` 与 `CleanupStateMachine` 仅提供单进程多线程内的锁序与状态机隔离，不覆盖跨进程同步或分布式通信集合。
4. **进程级硬崩溃与异步信号（`SIGKILL` / `SIGSEGV` / CUDA sticky error）**：
   - 进程异常终止或不可恢复的设备错误会绕过 Python `finally` 清理逻辑。
5. **测试运行器差异**：
   - 当前受限容器环境未安装 `pytest`（本阶段严格遵循零新包安装原则），全量测试通过 `python3 -m unittest discover -v` 与独立脚本执行并保留完整原始输出。
6. **远端仓库分支保护**：
   - GitHub 远端 `main` 分支当前 `protected=False`，仓库保护依赖严格的提交前/提交后审计流程，不得将其描述为已启用远端强制 Branch Protection。
