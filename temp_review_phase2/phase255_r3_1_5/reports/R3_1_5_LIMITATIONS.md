# Phase 2.5.5-R3.1.5 局限性与边界声明

1. **CPU-only 审计边界（非 CUDA 硬件认证）**：本阶段所有测试、故障注入与并发压测均在 CPU-only 环境（PyTorch `2.15.0+cpu`、`gpu_used=false`、`cuda_certification_completed=false`）下完成，绝不代表真实 CUDA/cuBLAS/cuBLASLt 硬件安全认证已通过。
2. **Python 同进程反射特权边界**：本阶段防护覆盖普通公开 API、普通属性赋值/删除、测试专用接口、未授权迁移与多线程竞争；Python 语言层面无法阻止同进程内拥有任意代码执行权限的调用者使用 `object.__setattr__`、`ctypes` 或直接操作底层内存。
3. **其他模块测试辅助参数披露**：全局扫描发现在 `stream_registry.py` 与 `workspace_clear_authorization.py` 的 `TransactionCoordinator.begin_transaction` 中仍保留有 `bypass_admission_for_test` 准入门控模拟参数（不修改状态机 `_state`/`_history`/`_corrupted`），后续阶段可视审查意见决定是否一并移出生产类。
4. **测试运行器与分支保护现状**：VM 未安装 `pytest`（使用 `python3 -m unittest`）；GitHub 远端 `main` 分支 `protected=False`，仍建议仓库管理员后续在 GitHub 启用 Branch Protection。
5. **实验与生产脚本边界**：未修改 `train_loop4.py`，未启动 Kaggle GPU 或 M1–M5 正式实验，两个 Kaggle 账号 GPU 额度 100% 保留。
