# Phase 2.5.5-R3.1.10 独立可复现性报告

## 1. 执行环境与隔离说明

- 独立临时工作树：`wt_phase255_r3_1_10`（从 `origin/review/phase-2-2-temp` @ `6234bf706ca0044368a0aca7c3322ea2c4d9529b` 全新检出）
- 环境变量：`PYTHONDONTWRITEBYTECODE=1`、`PYTHONHASHSEED=20261208`
- 运行平台：`Linux-6.12.105+-x86_64-with-glibc2.36`（`x86_64`, CPU 核心数 `2`）
- Python：`3.11.2 (main, Oct  7 2026, 12:35:07) [GCC 12.2.0]`
- PyTorch：`2.15.0+cpu`（`cuda_available=False`, `gpu_used=False`, `kaggle_gpu_hours_used=0.0`）
- 测试执行器：`python3 -m unittest`（环境未安装 `pytest`，如实记录）
- 隔离差异说明：复核在同一 CPU Linux 沙箱容器中通过全新 Git Worktree 执行，与原运行环境硬件架构一致；R3.1.9 只读目录在 `PYTHONDONTWRITEBYTECODE=1` 下执行且执行后 `git status` 为空，所有日志独立保存至 `phase255_r3_1_10/logs/`。

## 2. R3.1.9 全套 11 项命令独立重跑记录（只读目录 `phase255_r3_1_9/`）

| 编号 | 命令 | 退出码 | 测试数 | 通过数 | 耗时 | 独立日志文件 |
|---|---|---:|---:|---:|---:|---|
| `01_test_clear_api_ttl_guard` | `python3 -m unittest -v tests/test_clear_api_ttl_guard.py` | 0 | 8 | 8 | 0.1197s | `logs/independent_r319_01_test_clear_api_ttl_guard.log` |
| `02_test_stream_lock_ttl_race` | `python3 -m unittest -v tests/test_stream_lock_ttl_race.py` | 0 | 6 | 6 | 0.0873s | `logs/independent_r319_02_test_stream_lock_ttl_race.log` |
| `03_test_capability_ttl_semantics` | `python3 -m unittest -v tests/test_capability_ttl_semantics.py` | 0 | 10 | 10 | 0.0859s | `logs/independent_r319_03_test_capability_ttl_semantics.log` |
| `04_test_capability_toctou` | `python3 -m unittest -v tests/test_capability_toctou.py` | 0 | 9 | 9 | 0.2229s | `logs/independent_r319_04_test_capability_toctou.log` |
| `05_test_capability_attacks_24` | `python3 -m unittest -v tests/test_capability_attacks_24.py` | 0 | 24 | 24 | 0.0949s | `logs/independent_r319_05_test_capability_attacks_24.log` |
| `06_test_ast_scanner_regression` | `python3 -m unittest -v tests/test_ast_scanner_regression.py` | 0 | 7 | 7 | 0.1018s | `logs/independent_r319_06_test_ast_scanner_regression.log` |
| `07_test_cross_component_regression` | `python3 -m unittest -v tests/test_cross_component_regression.py` | 0 | 11 | 11 | 0.0805s | `logs/independent_r319_07_test_cross_component_regression.log` |
| `08_unittest_discover_all` | `python3 -m unittest discover -s tests -p test_*.py -v` | 0 | 75 | 75 | 0.3139s | `logs/independent_r319_08_unittest_discover_all.log` |
| `09_ast_scanner_cli` | `python3 diagnostics/production_test_interface_inventory.py diagnostics` | 0 | N/A | PASS | 0.0501s | `logs/independent_r319_09_ast_scanner_cli.log` |
| `10_structural_audit_cli` | `python3 diagnostics/additional_audit_scripts.py` | 0 | N/A | PASS | 0.0601s | `logs/independent_r319_10_structural_audit_cli.log` |
| `11_concurrency_stress_r319` | `python3 tests/run_concurrency_stress_r319.py` | 0 | N/A | PASS | 0.1652s | `logs/independent_r319_11_concurrency_stress_r319.log` |

详细 UTC 起止时间戳与机器可读摘要见 `artifacts/INDEPENDENT_R319_RERUN.json` 与 `logs/environment.json`。
