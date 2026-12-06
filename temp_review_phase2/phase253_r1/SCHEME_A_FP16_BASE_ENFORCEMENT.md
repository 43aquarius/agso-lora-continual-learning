# P0 修复报告：强制 Scheme A 冻结基座 FP16 (`SCHEME_A_FP16_BASE_ENFORCEMENT.md`)

- **状态**：`CODE_REMEDIATED_CPU_TESTED`（**CPU FP16 测试仅证明 dtype / `requires_grad` / 配对不变量，不证明真实 CUDA 前向传播**）
- **修改文件**（严格隔离于 `temp_review_phase2/phase253_r1/cpu_prototype/`）：
  - `model_adapter.py`（`643` 行）：`SchemeAPrecisionError` (`L24`)、`_wrap_peft_fp32` (`L182`)、`build_tiny_qwen2_peft` (`L217`)、`build_tiny_llama_peft` (`L254`)、`summarize_model_dtypes` (`L369`)、`validate_scheme_a_model` (`L425`)、`prepare_model_for_scheme_a` (`L564`)
  - `trainer.py`（`861` 行）：`PrototypeRunConfig.enforce_fp16_base`、`run_single_task` 训练前强制调用 `validate_scheme_a_model` (`L335`)
  - `__init__.py`：导出新增接口与异常
- **测试证据**：Suite `K_R1_P0_SCHEME_A_FP16_BASE`（**`18/18 PASS`**）

## 1. 复审发现与根因

Phase 2.5.3 中 `_wrap_peft_fp32()` 仅将可训练 LoRA 参数提升为 `torch.float32`，既未将冻结基座参数转换为 `torch.float16`，也未在训练入口校验实际存储 dtype。由于 `torch.amp.autocast('cuda', dtype=torch.float16)` **仅影响算子计算精度、绝不改变参数存储 dtype**，若基座仍以 `FP32` 驻留显存，T4 预算中 `01_base_model_fp16` 的前提将直接失效。

## 2. 确定性 7 步转换顺序 (`prepare_model_for_scheme_a`, `model_adapter.py:564`)

**严禁**对整个模型调用 `model.half()`（静态扫描确认 `no_whole_model_dot_half = true`），避免误将 LoRA A/B 转为 FP16：

1. **检查原始参数与 LoRA 标识**：拒绝空模型、无 LoRA 模型、预冻结 LoRA 或意外可训练的非 LoRA 基座参数；记录原始张量数与总 `numel`。
2. **仅将冻结基座参数转为 `torch.float16`**：逐一 `p.data = p.data.to(dtype=torch.float16)` 并保持 `requires_grad_(False)`（PyTorch `named_parameters()` 自动对 tied embeddings 去重，共享同一 `nn.Parameter` 对象）。
3. **仅将 LoRA A/B 参数转为 `torch.float32`**：`p.data = p.data.to(dtype=torch.float32)` 并保持 `requires_grad_(True)`。
4. **dtype 保留式设备迁移**：仅传 `device=`（不传 `dtype=`）调用 `model = model.to(device=target_dev)`，同步迁移参数与 buffer（如 rotary `inv_freq`），**兼容 `cpu`、`cuda` 与 `meta` 设备且不改变各参数独立 dtype**。
5. **迁移后重新扫描全部 `named_parameters()`**：核验张量数与总 `numel` 与步骤 1 完全一致。
6. **调用 `validate_scheme_a_model()`**：严格校验设备一致性、dtype、`requires_grad`、LoRA A/B 配对与 config 投影维度。
7. **任一条件违背立即 fail-closed 抛出 `SchemeAPrecisionError`**。

## 3. 严格精度不变量 (`validate_scheme_a_model`, `model_adapter.py:425`)

- **单设备一致性**：所有参数必须位于同一设备且匹配 `expected_device`（拒绝混合设备）。
- **CUDA 硬性不可绕过规则**：当实际设备或 `expected_device` 为 `cuda` 时，**强制要求 `require_fp16_base=True`**；若显式传入 `require_fp16_base=False` 立即抛 `SchemeAPrecisionError`。
- **冻结基座**：全部 `requires_grad=False`；**无条件拒绝** `torch.float64` 与 `torch.bfloat16`；`require_fp16_base=True` 时必须 100% 为 `torch.float16`。
- **LoRA A/B**：全部 `requires_grad=True`、100% 为 `torch.float32`、1-to-1 配对完整（无重复/孤立 `lora_A`/`lora_B`、秩一致、投影维度匹配 `model.config`）。
- **训练前自动门控（`trainer.py:335`）**：`run_single_task()` 启动即执行 `validate_scheme_a_model()`；`cfg.enforce_fp16_base=None` 时在 CUDA 上自动为 `True`（在 CPU 历史合成回归上为 `False` 以零改动保留全部 182 个旧测试），任务返回值记录完整 `scheme_a_dtype_summary`。

## 4. 显存预算一致性修订说明（Section 2.5）

- **`01_base_model_fp16` 的生效前提**：仅当 `validate_scheme_a_model(model, expected_device="cuda:0", require_fp16_base=True)` 返回 `fp16_budget_assumption_satisfied == True` 后，才可将 `01_base_model_fp16` 作为实际基座权重显存占用。
- **若冻结基座误留为 FP32 的额外显存代价**（公式 $\Delta = P_{\text{base}} \times 2\text{ B} / 2^{20}$）：
  - **Qwen2.5-1.5B-Instruct**（$P_{\text{base}} = 1,543,714,304$）：额外增加 **`+2,944.40 MiB`**（基座总占 `5,888.80 MiB`；在 `B=4, S=384` 下 `+40%` 激活保守上界将从 `12,852.26 MiB` 暴涨至 **`15,796.66 MiB` → OOM！**）。
  - **SmolLM2-1.7B-Instruct**（$P_{\text{base}} = 1,711,376,384$）：额外增加 **`+3,264.19 MiB`**（基座总占 `6,528.38 MiB`；`+40%` 激活保守上界将从 `12,937.99 MiB` 暴涨至 **`16,202.18 MiB` → OOM！**）。
- **Autocast 不改变存储 dtype**；GPU Pilot 执行任何训练步前，**必须**调用并打印 `summarize_model_dtypes(model)` 统计摘要。
- **诚实声明**：新增 validator 与预算公式修订**不等于**真实 T4 显存已实测验证。

## 5. CPU 测试结果（Suite `K`：`18/18 PASS`）

| 分类 | 用例数 | 关键覆盖点 | 证据类型 |
|---|---:|---|---|
| 正向转换与构建器 (`K1`, `K2`) | 3 | Qwen2 4L/28L & Llama 4L/24L FP32→FP16 基座 + FP32 LoRA、`requires_grad`、总 `numel` 不变 | CPU 实际测试（仅 dtype） |
| 负向 dtype / grad 篡改 (`K3–K7`) | 7 | 单基座改 FP32、BF16、FP64；单 LoRA 改 FP16；整模型 `.half()`；解冻基座；冻结 LoRA — 全部抛 `SchemeAPrecisionError` | CPU 实际测试 |
| 设备隔离与迁移 (`K8a–K8c`, `K9`) | 4 | `cpu` vs `meta` 混合设备拒绝、`expected_device="cuda:0"` 拒绝、CUDA 跳过 FP16 拒绝、`prepare_model_for_scheme_a(..., device="meta")` 迁移后复验 | **`meta` / mock 测试（非真实 CUDA）** |
| 训练入口门控 (`K10`) | 1 | `run_single_task(enforce_fp16_base=True)` 在前向/优化器前拒绝 FP32 基座 | CPU 实际测试 |
| 公式与配对 (`K11`, `K12a/b`) | 3 | FP32 额外 `2*P_base` 字节复核；孤立 `lora_A` 与零 LoRA 模型拒绝 | CPU 实际测试 |
