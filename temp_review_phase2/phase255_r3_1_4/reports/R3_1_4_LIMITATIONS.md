# Phase 2.5.5-R3.1.4 边界与局限性声明

1. **CPU-only 审计边界（非 CUDA 硬件认证）**：本阶段所有测试、故障注入与并发压测均在无 GPU 的 CPU 沙箱（PyTorch `2.15.0+cpu`、`gpu_used=false`）上执行。本报告仅证明控制面对象所有权、状态机初始化原子性、锁 LIFO 纪律与边界管理器引用不可替换性在 CPU 模拟下满足安全不变量，**绝不代表真实 CUDA/cuBLAS/cuBLASLt 多流硬件认证已完成**。
2. **Python 语言级底层绕过边界**：`__setattr__`、`__delattr__` 与 `__init_subclass__` 防护可阻断所有常规 Python 属性写入、删除与子类化攻击，但无法阻止同进程内具有 CPython 反射特权的恶意代码直接调用 `object.__setattr__`、`ctypes` 或篡改 `__dict__`。若未来需要对抗同进程不可信代码，必须采用进程级隔离而非纯 Python 封装。
3. **测试工具链说明**：当前沙箱未安装 `pytest`（`pytest_installed=false`），全部测试由标准库 `python3 -m unittest` 执行；所有断言、随机种子（`20261208`）与原始日志均完整保留以便外部独立复跑。
4. **GitHub 保护策略现状**：`main` 分支在 GitHub 远端当前未开启 Branch Protection（`protected=False`），本阶段通过隔离工作树、单目录 `git add` 与推送后 API 逐文件复核保证零越界改动，但仍建议仓库管理员后续在 GitHub 控制台启用分支保护规则。
5. **生产集成与实验边界**：本阶段未修改 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`，未启动任何 Kaggle GPU 内核或 M1–M5 正式实验；正式生产集成仍需在独立审核通过并完成真实 GPU 联调后再另行立项。
