# Phase 2.5.5-R3.1.8 实施报告

## 1. 原始问题（修改前 R3.1.7 复现证据）

在未修改任何历史目录的前提下，以只读方式导入 `temp_review_phase2/phase255_r3_1_7/` 复现问题，原始日志见 `logs/baseline_r317_reproduction.log`：

```text
=== R3.1.7 Baseline Forensics & Gap Reproduction ===
Timestamp UTC: 2026-12-09T12:06:38.576971+00:00
Target (read-only): temp_review_phase2/phase255_r3_1_7/

[Gap 1a] R3.1.7 validate_token at exact boundary (now == expires_at == 1005.0): {'valid': True, 'reason': None, 'token_id': 'tok-1-9c61311a6b7d', 'epoch': 1}
[Gap 1b] R3.1.7 inside CS at now=3000.0 (995s past expires_at=2005.0): verify_internal_cleanup_capability=True, unregister_stream_authorized=True, stream_still_present=False
[Gap 1c] R3.1.7 InternalCleanupCapability fields: ['token_id', 'coordinator_id', 'epoch', '_issuer_nonce'] (missing cleanup_tx_id, expires_at_monotonic)
[Gap 1d] R3.1.7 _PROTECTED_ATTRS contains _active_token_id: False
[Gap 2] R3.1.7 test_c3_01 uses cleanup_critical_section: False (only tests outside-CS refusal racing with revoke)
```

## 2. 最小化手术式修改清单（仅位于 `temp_review_phase2/phase255_r3_1_8/`）

1. `diagnostics/stream_registry.py`：
   - 为 `InternalCleanupCapability`（frozen dataclass + `__init_subclass__` 封装）新增 `cleanup_tx_id: str` 与 `expires_at_monotonic: float` 字段，将 Capability 强绑定至单一清理事务及单调时钟到期点。
2. `diagnostics/workspace_clear_authorization.py`：
   - 为 `WorkspaceClearToken` 新增 `cleanup_tx_id: str` 字段。
   - 在 `WorkspaceClearBoundaryManager._PROTECTED_ATTRS` 中补充 `_active_token_id`、`_active_token_epoch`、`_active_cleanup_tx_id`、`_active_token_expires_at_monotonic`、`_epoch`、`_consumed_tokens`、`_revoked_tokens`，内部全部通过 `object.__setattr__` 更新，彻底封堵外部属性篡改/删除。
   - 实施 **Option 2（严格端到端 Fail-Closed TTL）**：
     - `_validate_token_unlocked()`：校对 `cleanup_tx_id`、`expires_at_monotonic`，并将过期判定由 `time.monotonic() > token.expires_at_monotonic` 收紧为 `time.monotonic() >= token.expires_at_monotonic`（精确边界拒绝）。
     - `issue_internal_cleanup_capability()`：签发前校验撤销/消费、事务 ID 匹配与 `time.monotonic() < token.expires_at_monotonic`，并将 `cleanup_tx_id` 与 `expires_at_monotonic` 写入 Capability。
     - `_verify_internal_cleanup_capability_unlocked()`：在持续持有 Level 1 `_coord_lock` 下，校验 `cleanup_tx_id`、`expires_at_monotonic` 匹配并原子复验 `time.monotonic() >= self._active_token_expires_at_monotonic` -> 返回 `False`（拒绝新的流注销而不破坏当前临界区 `finally` 回收）。
   - 未引入任何 `clock_override`、`time_provider_for_test` 或测试专用参数。
3. `diagnostics/production_test_interface_inventory.py` 与 `diagnostics/additional_audit_scripts.py`：
   - 新增 `clock_or_time_provider_hook` 正则规则覆盖 `clock_override|time_provider|fake_clock|test_clock`，并将新增受保护授权属性纳入 `SENSITIVE_STATE_ATTRS`。
   - 结构审计补充对 `WorkspaceClearBoundaryManager` 五个核心授权方法的签名检查。

差异补丁已完整归档于 `artifacts/diff_r317_vs_r318_diagnostics.diff`。

## 3. 修改后运行验证与静态审计结果

- **动态测试**：61/61 单元测试全部通过（`logs/06_full_unittest_discover.log`），8/8 并发压力套件全部通过且无孤儿线程（`logs/09_concurrency_stress_r318.log`）。
- **静态分析**：AST 扫描器 0 HIGH、0 MEDIUM、0 直接状态写入、8 项白名单合法业务回调（`artifacts/ast_scanner_r318_output.json`）；结构审计 6/6 类封装通过、0 签名违规（`artifacts/structural_audit_r318_output.json`）。
