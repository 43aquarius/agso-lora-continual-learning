# Phase 2.5.5-R3.1.11 边界与尚未解决的限制

1. **严格 CPU-only 边界**：全程在 CPU-only 沙箱执行（`cuda_available=False`、`kaggle_gpu_hours_used=0.0`），使用 CPU Stub 后端，不构成真实 NVIDIA GPU / cuBLAS 硬件认证，亦不得据此启动 M1–M5 正式实验。
2. **AST 静态分析的保守边界**：为杜绝漏检，R3.1.11 审计器对门控至 `clear_fn()` 之间的未知辅助函数调用、动态调用与未支持语法（如 `yield`/`await`/`match`）采用 fail-closed 拒绝策略，而非跨过程符号执行；因此任何未来在此窗口新增的合法辅助函数都必须经过显式安全审查。
3. **底层同步 C++/CUDA API 启动后不可中断**：最终 TTL 门控保护的是调用前的线性化点；一旦底层同步 C++/CUDA 调用启动，无法也不宣称在中途安全撤销。
4. **GitHub Branch Protection 现状**：经 GitHub API 实测，`main` 与 `review/phase-2-2-temp` 当前均为 `protected=False`，仓库保护依赖严格工作树隔离、显式路径提交与远端 SHA 核验。
5. **测试执行器说明**：环境未安装 `pytest`，全部 78 项 R3.1.10 独立重跑与 102 项 R3.1.11 回归均通过 Python 3.11 标准库 `unittest` 执行。
