# Phase 2.5.5-R3.1.8 局限性与未验证边界声明

本报告严格披露本阶段无法验证及尚未解决的边界，避免任何过度声明：

1. **严格 CPU-only 范围限制**：本阶段全部测试均在无 GPU 的 CPU 环境运行（`cuda_available=False`, `gpu_used=False`, `nvidia_smi_available=False`），通过轻量桩对象（`CudaRuntimeBackend`）模拟 CUDA 同步、Graph Capture 探针与 cuBLAS Workspace 清理回调。**本阶段结果不构成真实 NVIDIA CUDA / cuBLAS / cuBLASLt 硬件运行时认证，也不代表 M1–M5 正式实验可直接启动。**
2. **测试运行器说明**：当前环境未安装 `pytest`（`pytest_installed=false`），全部测试使用 Python 3.11 标准库 `python3 -m unittest` 执行，无断言降级。
3. **Barrier 自由竞争的调度偏向披露**：在 `tests/run_concurrency_stress_r318.py` 的自由 Barrier 压力套件中，受 CPython GIL 线程唤醒顺序影响，`suite_1` 30 次自由竞争中观察到 `revoke_wins=30, cleanup_wins=0`，`suite_2` 25 次中观察到 `deleted_before_expiry=25, refused_at_or_after_expiry=0`。两种线性化顺序的确定性双向覆盖由 `test_b1_01`/`test_b1_02`/`test_b1_03` 及 `test_ttl_05`（Order A/B）中的显式 Event 同步提供证明。
4. **GitHub 分支保护状态披露**：实测远端 `main` 分支（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）的 GitHub Branch Protection 为 `protected=False`，仓库层面的写保护依赖人工/流程约束与推送后 API 核验，而非平台强制规则。
5. **Python 进程内反射边界**：Python 语言本身允许同进程代码通过 `object.__setattr__` 或 ctypes 绕过类级 `__setattr__` 保护；本阶段防护针对合法调用路径与常规误用/属性赋值攻击，无法防御同进程特权 C 扩展或直接内存篡改。
