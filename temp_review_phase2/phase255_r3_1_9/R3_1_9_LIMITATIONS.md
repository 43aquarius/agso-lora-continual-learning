# Phase 2.5.5-R3.1.9 局限性与未验证边界声明

1. **严格 CPU-only 边界**：本阶段全程未调用任何真实 NVIDIA GPU 或 Kaggle GPU（`cuda_available=False`, `gpu_used=False`, `kaggle_gpu_hours_used=0.0`），所有 CUDA 健康检查、设备/流同步与 cuBLAS Workspace 清理均使用 CPU 桩对象模拟。**本阶段结果不构成真实 NVIDIA 硬件上 cuBLAS / cuBLASLt 内部行为的认证，亦不代表 M1–M5 正式实验可直接启动。**
2. **不可逆同步 API 启动后的边界**：`verify_final_clear_authorization_unlocked()` 保证了在 `clear_fn()` 启动前若已到期绝不调用；但一旦 `clear_fn()` 启动进入底层 C++/CUDA 同步调用，运行时无法也不应在其执行中途强行中止。
3. **自由 Barrier 压力套件调度偏向**：在 `run_concurrency_stress_r319.py` 的 `suite_1` 与 `suite_2` 自由 Barrier 竞争中，受 CPython GIL 线程调度影响分别观察到单边胜出（`revoke_wins=30` 与 `deleted_before_expiry=25`）；双向确定性线性化已由 `test_b1_01`/`test_b1_02`/`test_b1_03`、`test_ttl_05` 及 `suite_9`/`suite_10` 显式同步证明。
4. **远端分支保护状态**：GitHub 远端 `main`（`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`）的 Branch Protection 当前为 `protected=False`，本阶段仅通过只读操作与推送后 API 核验确认未受改动。
5. **测试运行器**：当前环境未安装 `pytest`，全部 75 项测试使用标准库 `python3 -m unittest` 真实执行。
