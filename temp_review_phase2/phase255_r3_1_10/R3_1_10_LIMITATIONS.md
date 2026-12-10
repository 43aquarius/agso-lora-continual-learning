# Phase 2.5.5-R3.1.10 边界与限制声明

1. **严格 CPU-only 验证边界**：本阶段在 CPU-only 环境（`cuda_available=False`, `torch=2.15.0+cpu`, `kaggle_gpu_hours_used=0.0`）使用 CPU Stub 后端运行，**不构成真实 NVIDIA GPU / cuBLAS 硬件认证**，且严禁据此直接启动 M1–M5 正式实验。
2. **同步 C++/CUDA API 启动后不可中断语义**：最终 TTL 门控保证在调用 `clear_fn()` 之前的线性化点拒绝已过期令牌；一旦同步底层 API 启动执行，不强行中断正在进行的同步调用（已在 A9 中明确验证与界定）。
3. **测试工具链差异**：当前沙箱未安装 `pytest`，全部 75 项 R3.1.9 独立重跑与 78 项 R3.1.10 回归均使用 Python 3.11 标准库 `unittest` 执行并保存完整原始输出。
4. **GitHub Branch Protection 现状**：经 GitHub API 实时核验，`main` 与 `review/phase-2-2-temp` 当前均为 `protected=False`，仓库保护依赖本流程的严格路径限定、只读核验与远端 SHA 核对，未将 `protected=False` 误报为已启用保护。
