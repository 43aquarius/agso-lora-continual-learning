# Phase 2.5.2 基线核验报告 (`BASELINE_VERIFICATION.md`)

- **阶段**：Phase 2.5.2 — GPU Pilot Readiness Review（CPU-only / Review-only / 不启动 GPU）
- **核验日期**：2026-12-05
- **仓库**：`43aquarius/agso-lora-continual-learning`
- **工作分支**：`review/phase-2-2-temp`（通过独立 Git worktree 隔离执行，未改动主仓库 `main` 检出目录）
- **前置基线**：Phase 2.5.1-R2.1（独立审核结论：`PASS — CPU_CHECKPOINT_ATOMICITY_CLOSED`）

## 1. 基线核验总表

| # | 核验项 | 预期基线 | 实测结果 | 状态 | 证据等级 |
|---|---|---|---|---|---|
| 1 | 当前工作分支 | `review/phase-2-2-temp` | `review/phase-2-2-temp` | PASS | 已由实际命令验证 |
| 2 | Worktree 起始 `HEAD` | `8ae7e646adfb2d0d37b4ae65aa08dd8bbdcf2e3b` | `8ae7e646adfb2d0d37b4ae65aa08dd8bbdcf2e3b` | PASS | 已由实际命令验证 |
| 3 | R2.1 Parent Commit | `2a64780c6bb81b6f86a215d22c53c1330367594a` | `2a64780c6bb81b6f86a215d22c53c1330367594a` | PASS | 已由实际命令验证 |
| 4 | `main` 分支 `HEAD` | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f` | PASS | 已由实际命令验证 |
| 5 | 工作区初始状态 | 干净（无未提交修改） | 干净；仅新增 `temp_review_phase2/phase252/` | PASS | 已由实际命令验证 |
| 6 | 生产训练文件路径 | 指令写作 `kaggle_kernels/loop4_ablation_cross/train_loop4.py` | 仓库实际路径为 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（见 §2 说明） | **PATH DISCREPANCY (SHA MATCH)** | 已由实际命令验证 |
| 7 | 生产文件 Blob SHA | `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | `9462f2c5aeb8509f52223ebb381a3fecaab4bab5` | PASS | 已由实际命令验证 |
| 8 | 生产文件 SHA-256 | `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | PASS | 已由实际命令验证 |
| 9 | Phase 2.5.1-R2.1 历史文件 | `temp_review_phase2/phase251_r2_1/` 完整未改 | 共 26 个文件，全部存在、可读且 SHA-256 已固化于 `evidence/phase251_r2_1_integrity_sha256.csv` | PASS | 已由实际命令验证 |
| 10 | GPU / CUDA 状态 | 禁止启动 GPU / 禁止安装依赖 | `torch 2.15.0+cpu`, `torch.version.cuda=None`, `torch.cuda.is_available()=False` | PASS（CPU-only） | 已由实际命令验证 |

## 2. 路径差异如实披露（Production Path Discrepancy）

执行指令文本中引用的生产文件路径为：

- `kaggle_kernels/loop4_ablation_cross/train_loop4.py` → 经 `git ls-tree HEAD` 核查 **不存在（NOT FOUND）**。

仓库中实际存在的生产训练文件路径为：

- `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（`608` 行，`100644`）
- **Git Blob SHA**：`9462f2c5aeb8509f52223ebb381a3fecaab4bab5`（与指令给定基线**完全一致**）
- **SHA-256**：`ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`（与指令给定基线**完全一致**）

据此确认该差异属于指令文档中的目录名拼写遗漏（`_arch`），目标文件本身与保护基线字节级一致。本阶段严格未对该文件执行任何写操作。

## 3. 历史 Phase 2.5.1-R2.1 审查范围与实际代码路径

本次审查直接追踪 `temp_review_phase2/phase251_r2_1/cpu_prototype/` 全部 7 个 Python 源文件（合计 `3,716` 行）及生产基线 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（`608` 行），各文件行数与 SHA-256 见 `evidence/code_evidence_inventory.json`：

| 审查文件（相对仓库根目录） | 行数 | SHA-256 | 关键职责 |
|---|---:|---|---|
| `temp_review_phase2/phase251_r2_1/cpu_prototype/__init__.py` | 79 | `945e6a6f9ee77bc4a110d2f93fc520482048ac338677bb89f510a42f1e3a485e` | 包导出与 `MockStatefulGradScaler` 暴露 |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/adamw_sync.py` | 245 | `cebe0df68594e65bbb054319969a8db319a0687eb05e8383a528494efc8a2311` | AdamW 一阶矩 `exp_avg` 同步（S1 / S3c / S3f） |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/checkpoint.py` | 1,207 | `a75b91157011e21b20b56ed0c6fb61572d1fc07a7c3f1a5a11a864defeda439f` | 任务边界 checkpoint 保存、校验、原子恢复与 RNG/config canonicalization |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/m5_math.py` | 582 | `abf3d887eca4efcc8c02e1ef49e16367efc30dd80ebbb74be8a02055df0652f6` | `FactoredAnchorBank`、`SubspaceBank`、FP64 因子化 M5 QP 求解与安全裕度 |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/model_adapter.py` | 245 | `737ab5916c32bfb8a38a2e063f5fcb43ddbae593b104517dbd56d52930b3e682` | PEFT LoRA 注入、动态配对发现与维度/dtype 断言 |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/trainer.py` | 587 | `e70be5a7938df20cd362edee1e8474a6b4178e86f2601edab210f6ecedd2518d` | 任务训练循环、微批次累积、`b_reg`、AGSO 投影、Task-start 快照 |
| `temp_review_phase2/phase251_r2_1/cpu_prototype/tx_manager.py` | 771 | `9bccfed528bce38f4ce765c405f1f1e651b626a1ece40cecbe2bf1d39690fbe3` | 单步事务状态机、快照、回滚、scheduler/scaler 交互、`FATAL_CORRUPTED` 锁存 |
| `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` | 608 | `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87` | 正式 Loop 4 Kaggle T4 生产训练脚本（只读参照） |

R2.1 全部 26 个历史文件（含测试脚本与报告）的完整 SHA-256 清单已归档至 `evidence/phase251_r2_1_integrity_sha256.csv`。

## 4. 本地 Python / PyTorch 环境与历史 Kaggle 环境对比

本次审查**未执行任何 `pip install`、升级或全局环境修改**。

| 组件 | 本地审查环境（实测） | `requirements.txt` 约束 | 历史 Kaggle T4 环境（`analysis.md` 记录） | 差异风险提示 |
|---|---|---|---|---|
| Python | `3.11.2` | 未锁定 | 未记录具体 patch 版本 | 需在 GPU Pilot 阶段 A 实测探测 |
| 操作系统 | `Linux-6.12.105+-x86_64-with-glibc2.36` | — | Kaggle Linux 容器 | — |
| `torch` | `2.15.0+cpu` | `>=2.1.0` | `2.11.0+cu130` | 版本跨度较大；`GradScaler` 与 SDPA 后端行为须在 Kaggle 实测 |
| CUDA | `None`（`cuda_available=False`） | — | `cu130`（Tesla T4 16GB） | 本地无 GPU，**严禁**将本地测试外推为 CUDA 行为 |
| `transformers` | `5.26.0` | `>=4.45.0` | Kaggle 预装版本（4.x/5.x 需实测） | **高风险**：5.x 与 4.x 在 `rope_theta` / `rope_parameters` / `layer_types` 序列化格式上存在差异，影响 `canonical_model_config` 跨环境恢复（见 `MODEL_COMPATIBILITY_AUDIT.md`） |
| `peft` | `0.22.0` | `>=0.13.0` | Kaggle 预装版本 | 需确认 `target_modules` 命名与 `lora_A.default.weight` 稳定性 |
| `numpy` | `2.1.3` | 未锁定 | — | FP64 求解器依赖 NumPy/LAPACK |
| `scipy` | `1.15.2` | 未锁定 | — | — |

## 5. 历史 Phase 2.5.1 演进链与保护边界确认

- `a3533cdbcbc8f10ea5c0f30b51e77578550bb6cb`：Phase 2.5.1（CPU 原型初版）
- `ab40a3449efa499bf300d298c0b9715b33dcb0f3`：Phase 2.5.1-R1（7 项审计发现整改）
- `2a64780c6bb81b6f86a215d22c53c1330367594a`：Phase 2.5.1-R2（不可变 HF revision、隔离 RNG 校验、canonical config）
- `8ae7e646adfb2d0d37b4ae65aa08dd8bbdcf2e3b`：Phase 2.5.1-R2.1（`prev_b_snapshots` 纳入原子 `try/except`、`pruned_heads` 移出排除表）

保护边界核验结论：

- `main` 分支未修改；
- `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py` 未修改；
- 论文、正式实验注册表及全部历史 Phase 文件（含 `phase251_r2_1/`）未修改；
- 未启动任何 Kaggle GPU Notebook、未运行 CUDA 训练、未下载任何模型权重或大型数据集、未安装任何新依赖。
