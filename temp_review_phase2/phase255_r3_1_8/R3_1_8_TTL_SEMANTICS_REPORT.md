# Phase 2.5.5-R3.1.8 Capability TTL 语义法证报告

## 1. 原始问题与 R3.1.7 复现

R3.1.7 中 `WorkspaceClearToken.expires_at_monotonic` 存在两处语义缺口（见 `logs/baseline_r317_reproduction.log`）：
- **缺口 1a**：`_validate_token_unlocked()` 使用 `time.monotonic() > token.expires_at_monotonic`，在精确边界 `now == expires_at_monotonic` 时仍返回 `valid=True`。
- **缺口 1b**：`_verify_internal_cleanup_capability_unlocked()` 未复验单调时钟，导致进入 `cleanup_critical_section()` 后即便时钟推进超出 TTL 995 秒，调用 `unregister_stream_authorized()` 仍返回 `True` 并删除流。

## 2. 语义选型：明确采用方案二（Option 2：严格端到端 Fail-Closed TTL）

### 2.1 定义
- **有效谓词**：严格定义为 `time.monotonic() < expires_at_monotonic`。
- **精确边界**：当 `time.monotonic() == expires_at_monotonic` 或更大时，授权立即失效（Fail-Closed）。
- **双点原子校验**：
  1. 进入临界区前（`_validate_token_unlocked()`）及签发 Capability 前（`issue_internal_cleanup_capability()`）在 Level 1 `_coord_lock` 下检查 TTL。
  2. 临界区内每次执行 `execute_authorized_stream_unregister()` 前，在持续持有 Level 1 `_coord_lock`（`Level 1 -> Level 2 StreamRegistry._lock`）下由 `_verify_internal_cleanup_capability_unlocked()` 再次原子检查 TTL。

### 2.2 为什么选择方案二而非方案一
1. **系统安全目标**：若调用方在临界区内发生长时间阻塞（例如 GC 停顿或外部 I/O 延迟），无限期延长的 Capability 会扩大越权窗口；方案二确保授权时效有严格上界。
2. **CUDA 清理事务完整性与无竞态线性化**：由于每次授权流注销均在持有 Level 1 `_coord_lock` 下连续执行「TTL 复验 -> 获取 Level 2 `StreamRegistry._lock` -> 删除流 -> 释放 Level 2」，不存在「校验通过 -> 等待锁 -> 过期后仍删除」的 TOCTOU 窗口。
3. **撤销原子性与故障恢复**：临界区内 TTL 到期拒绝新的流注销时，不会在中途非法解封边界或篡改状态机，而是抛出 `StreamAdmissionError` 由临界区 `finally` 块统一消费令牌、恢复状态机至 `IDLE` 并解封三路准入门控，杜绝半清理或状态分裂。

## 3. 测试时钟隔离说明（零生产后门）

全部 TTL 确定性测试均位于 `tests/test_capability_ttl_semantics.py`，通过测试侧 `unittest.mock.patch("diagnostics.workspace_clear_authorization.time.monotonic", ...)` 注入受控单调时钟，**零 `time.sleep()` 主同步**，且生产代码签名中**不存在任何 `clock_override` 或 `time_provider_for_test` 参数**（已由 `test_ttl_10` 与 AST 扫描器双重验证）。

## 4. 全部 10 项 TTL 边界测试实测结果（`logs/01_ttl_semantics.log`）

| 测试用例 | 覆盖场景 | 预期行为 | 实测结果 |
| :--- | :--- | :--- | :---: |
| `test_ttl_01_expired_1s_before_cs_entry_refused` | 临界区进入前 1s 过期 | 拒绝进入临界区，流保留 | PASS |
| `test_ttl_02_exact_boundary_now_equals_expires_at_refused_fail_closed` | 精确边界 `now == expires_at` | Fail-Closed 拒绝，流保留 | PASS |
| `test_ttl_03_valid_before_cs_entry_allowed` | 过期前 (`now < expires_at`) | 允许进入临界区并注销流 | PASS |
| `test_ttl_04_expired_after_entering_cs_refuses_stream_unregister_option2` | 进入临界区后 TTL 到期 | 到期前允许、到期后拒绝新注销 | PASS |
| `test_ttl_05_ttl_expiry_vs_stream_unregister_deterministic_both_orders` | TTL 到期与注销确定性双顺序 | 先注销则成功；先过期则拒绝且流保留 | PASS |
| `test_ttl_06_ttl_expiry_vs_revocation_deterministic_linearization` | TTL 到期与撤销并发竞争 | 线性化干净恢复至 `IDLE`，流保留 | PASS |
| `test_ttl_07_expired_token_reentering_cs_refused` | 过期 token 重复尝试进入临界区 | 连续 3 次均拒绝 | PASS |
| `test_ttl_08_expired_capability_replayed_in_another_transaction_refused` | 过期 Capability 跨事务重放 | 在新事务临界区内拒绝 | PASS |
| `test_ttl_09_issue_capability_refused_when_token_expired` | 过期 token 申请签发 Capability | 拒绝签发 (`token_expired`) | PASS |
| `test_ttl_10_no_clock_override_or_time_provider_in_production_signatures` | 生产接口时钟后门检查 | 零违规参数 | PASS |
