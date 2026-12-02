# Phase 2.1 审核补充报告 (`PHASE_2_1_REVIEW_SUPPLEMENT.md`)

- **仓库分支**：`main`（与 `origin/main` 同步）
- **完整 HEAD Commit SHA**：`58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`
- **审计性质**：严格只读审计（未修改任何代码、原始数据、日志或论文源码；旧版 `experiment_registry.csv` 保持原样，新版保存为 `experiment_registry_v2.csv`）

---

## 一、多种子实验的跨 Loop 与跨代码版本问题

当前仓库中 `Qwen/Qwen2.5-1.5B-Instruct` 的 3-seed 对照组（`seq_lora` vs. `mid_agso_lora, tau=-0.15`）并非在同一次脚本运行中完成，而是跨越了 **Inner Loop 1 / Loop 3 / Loop 4** 三个不同版本的 Kaggle 脚本：

| 对照组 | Run ID | Seed | 所属 Loop | 脚本路径与 Git Commit SHA | `build_datasets()` 指纹 | 训练超参配置 |
|---|---|---:|---|---|---|---|
| `seq_lora` | `run_001` | 42 | Loop 1 (v2) | `train_h1_h2.py` (`7f3a82081f70`) | `8de89082def9` | `r=16, lr=2e-4, ep=2, bs=16, wd=0.01` |
| `seq_lora` | `run_009` | 1024 | Loop 3 (v4) | `train_loop3.py` (`9c1b24fbb3f2`) | `8de89082def9` | 同上 |
| `seq_lora` | `run_015` | 2026 | Loop 4 (v5) | `train_loop4.py` (`fca67a204eb6`) | `8de89082def9` | 同上 |
| `mid_agso_lora` ($\tau=-0.15$) | `run_011` | 42 | Loop 3 (v4) | `train_loop3.py` (`9c1b24fbb3f2`) | `8de89082def9` | 同上 + `lam_B=0.05, tau=-0.15` |
| `mid_agso_lora` ($\tau=-0.15$) | `run_014` | 1024 | Loop 4 (v5) | `train_loop4.py` (`fca67a204eb6`) | `8de89082def9` | 同上 + `lam_B=0.05, tau=-0.15` |
| `mid_agso_lora` ($\tau=-0.15$) | `run_016` | 2026 | Loop 4 (v5) | `train_loop4.py` (`fca67a204eb6`) | `8de89082def9` | 同上 + `lam_B=0.05, tau=-0.15` |

**跨版本差异与不可控因素核查**：
1. **数据集划分完全一致**：四个脚本的 `build_datasets()` 源码 SHA256 完全相同（`8de89082def9`），训练与验证数据划分一致。
2. **代码版本不一致（存在跨 Loop 差异）**：`run_001` 与 `run_011` 分别运行在 Loop 1（`7f3a8208`）和 Loop 3（`9c1b24fb`）；`run_009` 与 `run_014` 分别运行在 Loop 3 与 Loop 4；仅 `run_015` 与 `run_016`（seed 2026）在同一次 Kaggle 会话（Loop 4）中连续运行。
3. **不可控底层环境差异**：不同日期的 Kaggle Tesla T4 宿主机驱动版本、HuggingFace Hub 缓存状态以及未固定的 cuDNN 非确定性算子可能引入微小浮点漂移。
4. **结论**：**不得将当前 3-seed 结果宣称为“严格同代码版本、同会话的配对实验”**；在 Phase 2.3 中应使用统一清洁代码在同版本下重跑配对消融。

---

## 二、随机性来源逐项审计

检查 `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（L49、L65–69、L185–265、L357、L442）：

| 随机性来源 | 是否受 `run_seed` 控制 | 源码依据（行号） | 审计结论 |
|---|---|---|---|
| Python `random` | **是** | `L66: random.seed(seed)`；`L442: random.Random(run_seed + t_idx * 100 + epoch).shuffle(train_data)` | 控制每个 epoch 的样本打乱顺序 |
| NumPy (`np.random`) | **否（未导入/未设种）** | 全文未导入 `numpy` | 无直接调用，但第三方库（如 `datasets`/`transformers`）内部如调用 `numpy` 则不受控 |
| PyTorch CPU | **是** | `L67: torch.manual_seed(seed)` | 控制 LoRA `lora_A` Kaiming 初始化及 dropout |
| PyTorch CUDA | **部分** | `L69: torch.cuda.manual_seed_all(seed)` | **未设置** `torch.backends.cudnn.deterministic = True` 与 `torch.use_deterministic_algorithms(True)`，CUDA 原子加仍存在非确定性 |
| LoRA 初始化 | **是** | `L357: set_seed(run_seed)` 早于 `L379: get_peft_model(...)` | 不同 `run_seed` 产生不同 `lora_A` 初始权重（`lora_B` 零初始化） |
| DataLoader shuffle | **是（手动列表切片）** | 未使用 `torch.utils.data.DataLoader`，改由 `L442` 手动 `shuffle` | 受 `run_seed` 控制 |
| **数据集采样（400 条子集）** | **否（写死 `SEED=42`）** | `L49: SEED = 42`；`L201, L202, L221, L222, L238, L239, L253, L254, L265` 全部调用 `.shuffle(seed=SEED)` | **严重局限**：三种子实验使用的是完全相同的 400 条训练样本与 120/80/160 条测试样本，未检验数据采样方差 |

---

## 三、Seed 1024 下 `BWT` 反向劣于基线的专项分析

在 `seed = 1024` 下，配对结果为：
- `run_009` (`seq_lora`, s1024)：`OP = 69.06%`，**`BWT = -6.5267%`**，`CCS = 82.57`（任务终值：`T1=63.33, T2=81.67, T3=46.25, T4=85.00`；各任务刚学完时峰值：`T1=85.00, T2=80.83, T3=45.00`）。
- `run_014` (`mid_agso_lora`, $\tau=-0.15$, s1024)：`OP = 69.48%`，**`BWT = -8.0533%`**，`CCS = 82.47`（任务终值：`T1=66.67, T2=81.67, T3=46.25, T4=83.33`；各任务刚学完时峰值：`T1=85.83, T2=81.67, T3=51.25`）。

**为什么不能仅凭平均 OP 宣称全面优于基线？**
1. **高可塑性带来的峰值基数效应**：在 `run_014` 中，`T3_GSM8K_Math` 刚学完时冲到了 `51.25%`（比 `seq_lora` 的 `45.00%` 高 `6.25` 个百分点），但学完 `T4` 后回落到 `46.25%`（单任务回撤 `-5.00%`，而 `seq_lora` 是从 `45.00%` 升至 `46.25%`，`+1.25%`）。这导致 `run_014` 虽然最终 `T1` 比基线高 `+3.34%`（`66.67% vs 63.33%`）、最终 `OP` 也略高 `+0.42%`，但在 `BWT`（相对自身峰值回撤）与 `CCS`（`82.47 vs 82.57`）上**反而略低于 `seq_lora`**。
2. **统计显著性不足**：在 3 个随机种子（`42, 1024, 2026`）下使用无偏样本标准差（`ddof=1`），`mid_agso_lora` ($\tau=-0.15$) 的 `OP` 为 `72.61% ± 2.71%` vs `seq_lora` `70.83% ± 1.88%`，`BWT` 为 `-4.03% ± 3.84%` vs `-4.77% ± 2.06%`，方差区间高度重叠，当前 3 种子样本量尚不足以宣称“在所有指标上均统计显著优于基线”。

---

## 四、新版实验登记表 (`experiment_registry_v2.csv`)

已保留原 `experiment_registry.csv` 不变，并生成新版 `experiment_registry_v2.csv`（共 **19 行** = **18 组成功运行 + 1 组 Kaggle Kernel v1 `FAILED` 运行**），新增了全部 8 个强制审计字段：`Code_Commit_SHA`、`Config_Hash`、`Dataset_Split_Hash`、`Evaluation_Script_Version`、`Train_Sample_Count`、`Test_Sample_Count`、`Seed_Implementation`、`Failure_Reason`。
