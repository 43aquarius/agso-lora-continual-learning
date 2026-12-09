# Phase 2.5.5-R3.1.8: Capability 过期授权语义法证、撤销竞争测试纠正与独立安全回归

## 1. 阶段定位与执行边界

- **仓库与分支**: `43aquarius/agso-lora-continual-learning` @ `review/phase-2-2-temp`
- **实际远程基线 HEAD**: `a7541c5721ded81079c4606f476ab7e2464bb716`（Phase 2.5.5-R3.1.7）
- **主分支保护基线**: `main` = `58ffeba94d0aaae8f331a9e1c18ee2f022a5839f`（注：GitHub Branch Protection 当前为 `protected=False`，本阶段仅通过只读策略与远端核验确保未改动）
- **正式训练脚本基线**: `kaggle_kernels/loop4_ablation_cross_arch/train_loop4.py`（Blob SHA `9462f2c5aeb8509f52223ebb381a3fecaab4bab5`，SHA-256 `ad9ab4e57b3af47bfd90f4f0c23af8a0701ae0697d2f76e7bea6c435d5d17a87`）
- **运行环境**: 严格 CPU-only（`cuda_available=False`，`gpu_used=False`，`torch_cuda_available=False`，`nvidia_smi_available=False`，Python 3.11，`torch=2.15.0+cpu`，随机种子 `20261208`，测试运行器 `python3 -m unittest`）

## 2. 本阶段解决的两个核心问题

1. **Capability 过期授权语义（Option 2 严格端到端 Fail-Closed TTL）与事务绑定增强**：
   - 修复 R3.1.7 中 `_validate_token_unlocked()` 使用 `>` 导致精确边界 `now == expires_at_monotonic` 放行的问题，改为严格 `now < expires_at_monotonic`（`now >= expires_at_monotonic` 即判定过期拒绝）。
   - 修复 R3.1.7 中 `_verify_internal_cleanup_capability_unlocked()` 进入临界区后不再复验 TTL 的缺口，在持续持有 Level 1 `_coord_lock` 下对每次 `execute_authorized_stream_unregister()` 原子复验单调时钟 TTL。
   - 在 `WorkspaceClearToken`、`WorkspaceClearBoundaryManager._active_cleanup_tx_id` 与 `InternalCleanupCapability` 中引入逐事务唯一的 `cleanup_tx_id` 与 `expires_at_monotonic` 绑定，并将 `_active_token_id`、`_active_token_epoch`、`_active_cleanup_tx_id`、`_active_token_expires_at_monotonic`、`_epoch`、`_consumed_tokens`、`_revoked_tokens` 全部纳入 `_PROTECTED_ATTRS`。
2. **纠正撤销与注销竞争测试（C3-01）与完整线性化证明**：
   - 复现 R3.1.7 `test_c3_01` 仅在临界区外并发执行撤销与注销的覆盖不足。
   - 重新实现 4 个确定性 Barrier/Event 真实临界区竞争场景（撤销优先、清理优先、同步 Barrier 双向线性化、临界区异常退出与撤销竞争），并保留全部历史回归与 24 项 Capability 攻击矩阵。

## 3. 核心验证结果总览

| 验证项 | 命令 | 退出码 | 实测结果 | 日志 |
| :--- | :--- | :---: | :--- | :--- |
| R3.1.7 基线问题复现 | 只读复现脚本 | `0` | 确认 4 项 TTL/绑定缺口与 C3-01 临界区外缺口 | `logs/baseline_r317_reproduction.log` |
| TTL 语义边界测试 | `python3 -m unittest -v tests/test_capability_ttl_semantics.py` | `0` | 10/10 PASS (0 FAIL, 0 SKIP) | `logs/01_ttl_semantics.log` |
| 撤销与注销线性化测试 | `python3 -m unittest -v tests/test_capability_toctou.py` | `0` | 9/9 PASS (0 FAIL, 0 SKIP) | `logs/02_revocation_linearization.log` |
| 24 项 Capability 攻击套件 | `python3 -m unittest -v tests/test_capability_attacks_24.py` | `0` | 24/24 PASS (0 FAIL, 0 SKIP) | `logs/03_capability_attacks_24.log` |
| AST 扫描器回归测试 | `python3 -m unittest -v tests/test_ast_scanner_regression.py` | `0` | 7/7 PASS (0 FAIL, 0 SKIP) | `logs/04_ast_scanner_regression.log` |
| 跨组件 18 项回归测试 | `python3 -m unittest -v tests/test_cross_component_regression.py` | `0` | 11/11 PASS (0 FAIL, 0 SKIP) | `logs/05_cross_component_regression.log` |
| 全量单元测试发现 | `python3 -m unittest discover -s tests -p "test_*.py" -v` | `0` | **61/61 PASS (0 FAIL, 0 SKIP)** | `logs/06_full_unittest_discover.log` |
| 生产接口 AST 扫描 | `python3 diagnostics/production_test_interface_inventory.py diagnostics` | `0` | 0 HIGH / 0 MEDIUM / 0 Direct Writes / 8 Allowlisted | `logs/07_ast_inventory_cli.log` |
| 结构安全审计 | `python3 diagnostics/additional_audit_scripts.py` | `0` | 6/6 类封装、0 签名违规、原子委托验证通过 | `logs/08_structural_audit_cli.log` |
| 8 组确定性并发压力测试 | `python3 tests/run_concurrency_stress_r318.py` | `0` | 8/8 套件通过、0 孤儿线程、0 死锁 | `logs/09_concurrency_stress_r318.log` |

## 4. 最终判定

**`READY_FOR_INDEPENDENT_REVIEW`**（仅限 CPU-only 并发与授权逻辑范围；不构成 CUDA 硬件认证，未启动 M1–M5 正式实验）。详见 `reports/R3_1_8_FINAL_VERDICT.md`。
