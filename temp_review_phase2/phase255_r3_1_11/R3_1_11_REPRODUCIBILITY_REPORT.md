# Phase 2.5.5-R3.1.11 可复现性报告

- 独立工作树：`wt_phase255_r3_1_11`（检出于 `e4ed7ca03a193bdeb3e9fd78f80bac699c487dee`）
- 环境变量：`PYTHONDONTWRITEBYTECODE=1`、`PYTHONHASHSEED=20261208`
- 平台：`Linux-6.12.105+-x86_64-with-glibc2.36`（`x86_64`，CPU 核心 `2`）
- Python：`3.11.2 (main, Oct  7 2026, 12:35:07) [GCC 12.2.0]`
- PyTorch：`2.15.0+cpu`（`cuda_available=False`, `gpu_used=False`, `kaggle_gpu_hours_used=0.0`）
- 测试框架：`python3 -m unittest`（沙箱未安装 `pytest`，如实记录）
