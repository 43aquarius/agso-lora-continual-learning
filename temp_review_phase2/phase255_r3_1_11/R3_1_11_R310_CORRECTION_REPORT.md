# Phase 2.5.5-R3.1.11 对 R3.1.10 报告事实错误的纠错报告

## 1. 历史目录保护声明

遵循只读保护原则，`temp_review_phase2/phase255_r3_1_10/R3_1_10_PRODUCTION_API_AUDIT.md` 原文件保持 **100% 未修改**，全部纠错说明仅记录于 R3.1.11 目录。

## 2. 核实的事实错误与根因

- **错误位置**：`temp_review_phase2/phase255_r3_1_10/R3_1_10_PRODUCTION_API_AUDIT.md` 第 13 行原文称“AST 扫描器共扫描 `0` 个诊断模块”。
- **根因定位**：R3.1.10 报告生成脚本读取了不存在的 JSON 键 `ast_out.get('files_scanned', [])`，而 `ast_scanner_r3110_output.json` 实际键名为 `scanned_files`（以及 `high_risk_count`、`medium_risk_count`、`allowlisted_count`、`direct_state_writes_count`）。
- **核对后的真实数据（来自 `phase255_r3_1_10/artifacts/ast_scanner_r3110_output.json` 及 R3.1.11 独立重跑 `logs/AST_SCANNER.log`）**：
  - 实际扫描目录：`diagnostics`
  - 实际扫描文件数：**`6`**（`__init__.py`, `cleanup_state_machine.py`, `stream_registry.py`, `worker_registry.py`, `workspace_clear_adapter.py`, `workspace_clear_authorization.py`）
  - 高风险违规数（`high_risk_count`）：**`0`**
  - 中风险违规数（`medium_risk_count`）：**`0`**
  - 直接状态写违规数（`direct_state_writes_count`）：**`0`**
  - 允许列表命中数（`allowlisted_count`）：**`8`**（已审计白名单注册项数：`21`）

## 3. R3.1.10 其他报告交叉一致性核验

经核对 R3.1.10 其余 13 份报告中的测试总数（75/78）、10 组并发压力统计、`SHA256SUMS`（62 文件）、Commit SHA 与时间戳，均与原始日志及 JSON 产物一致，未发现其他数字或文件清单矛盾。差异对比详见 `artifacts/R310_CORRECTION_DIFF.md`。
