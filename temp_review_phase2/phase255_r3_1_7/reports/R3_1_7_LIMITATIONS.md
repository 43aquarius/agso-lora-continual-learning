# Phase 2.5.5-R3.1.7 限制条件与非认证声明

## 1. 严格 CPU-only 边界（非 CUDA 安全认证）

本阶段全部 82 项单元/安全/TOCTOU/回归测试与 8 组确定性并发压测均在无 GPU 环境下执行（`cuda_available=false`, `gpu_used=false`, `kaggle_gpu_hours_used=0.0`），使用模拟后端 `FakeCudaHarness` / `SynchronizedTestBackend`。**本阶段结果绝不构成真实 NVIDIA CUDA / cuBLAS / cuBLASLt 运行时安全认证**，亦未启动 M1–M5 正式实验或消耗任何 Kaggle GPU 额度。

## 2. 语言层与运行环境限制

1. **CPython 同进程反射底线**：`__setattr__`/`__delattr__` 与 `__init_subclass__` 封闭机制阻断了所有正常/误用生产调用路径与测试钩子泄露，但无法防御已拥有同进程任意代码执行权限的攻击者直接调用 `object.__setattr__` 或修改 `obj.__dict__`。
2. **测试运行器**：当前环境未安装 `pytest`，全部测试通过 Python 标准库 `python3 -m unittest` 执行并如实记录于 `logs/environment.json`，未擅自安装或升级依赖。
3. **AST 扫描器边界**：静态 AST 扫描覆盖直接调用、局部别名赋值、`**kwargs` 与动态 `setattr`，但对于运行期通过 `eval`/`exec`/`getattr` 动态拼接字符串生成的回调路径仍需结合代码审查与动态测试共同把关。

## 3. 仓库治理外部限制

GitHub 远端 `main` 分支的 Branch Protection 当前仍为 `protected=False`（未开启服务端强保护），本阶段通过隔离工作树、仅暂存 `temp_review_phase2/phase255_r3_1_7/`、禁止 force push 及推送后 GitHub API 逐项核验保证 `main` 与历史目录零变动。
