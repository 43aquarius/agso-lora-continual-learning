# Phase 2.5.5-R3.1.6 限制条件与非认证声明

## 1. 严格 CPU-only 审计边界（非 CUDA 安全认证）

本阶段所有测试（15 组单元/攻击套件、13 项故障注入场景、8 组并发压力测试）均在无 GPU 的 CPU-only 环境下执行（`cuda_available=false`, `gpu_used=false`），使用模拟后端与模拟清理回调。**本阶段全部 CPU 测试通过绝不构成真实 CUDA 运行时安全认证**，也不代表已获批进入真实 GPU 训练循环或启动 M1–M5 正式实验。

## 2. Python 运行时边界限制

1. **同进程反射能力**：Python 的 `__setattr__`/`__delattr__` 与 `__init_subclass__` 封闭机制有效阻断了全部正常调用路径、误用调用路径、duck-typing 替身混入与子类注入，但无法阻止已获得同进程任意代码执行权限的调用者通过 `object.__setattr__` 或直接改写 `obj.__dict__` 实施内存级篡改。
2. **测试运行器说明**：当前沙箱环境未安装 `pytest`，全部单元与攻击测试通过 Python 标准库 `python3 -m unittest` 执行；严格遵循“不随意安装/升级依赖”的原则并如实记录于 `logs/environment.json`。

## 3. 仓库治理外部限制

- GitHub 远端 `main` 分支的 Branch Protection 当前状态为 `protected=False`（未开启服务端强保护），本阶段通过隔离工作树、仅暂存 `temp_review_phase2/phase255_r3_1_6/`、禁止 force push 及推送后 GitHub API 逐项核验维持零破坏约束，该外部配置限制如实披露供仓库管理员知悉。
