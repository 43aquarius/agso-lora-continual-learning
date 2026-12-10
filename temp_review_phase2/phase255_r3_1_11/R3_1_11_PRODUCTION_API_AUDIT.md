# Phase 2.5.5-R3.1.11 生产 API 与白名单审计报告

依据 `logs/AST_SCANNER.log` 真实扫描输出：

- 扫描目录：`diagnostics`
- 实际扫描文件数：**`6`**（`__init__.py`, `cleanup_state_machine.py`, `stream_registry.py`, `worker_registry.py`, `workspace_clear_adapter.py`, `workspace_clear_authorization.py`）
- 高风险违规数（`high_risk_count`）：**`0`**
- 中风险违规数（`medium_risk_count`）：**`0`**
- 直接状态写违规数（`direct_state_writes_count`）：**`0`**
- 合法回调白名单命中数（`allowlisted_count`）：**`8`**（白名单注册总项数：`21`）
- 结构化签名检查（`signature_violations`）：**`[]`**（0 违规）
- 6 个核心安全类封禁子类化（`all_classes_sealed`）：**`True`**
