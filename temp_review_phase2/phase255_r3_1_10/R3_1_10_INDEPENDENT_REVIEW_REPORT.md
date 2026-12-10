# Phase 2.5.5-R3.1.10 独立复核报告

## 1. 复核目标与独立性说明

本报告基于新建隔离工作树 `wt_phase255_r3_1_10`（检出于远程最新提交 `6234bf706ca0044368a0aca7c3322ea2c4d9529b`）对 R3.1.9 全部生产代码、测试套件、AST/结构审计器与并发压力测试进行端到端独立复核，未复用任何历史日志数字。

## 2. R3.1.9 两个 P1 修复的独立验证结论

1. **P1-A（真实清理 API 调用前最终 TTL 授权门控）**：**确认有效（PASS）**。
   - 在 `phase255_r3_1_9/` 只读目录独立重跑 A1–A8 全部 8/8 通过；在 `phase255_r3_1_10/` 新增 A9 与 C1 后 10/10 通过。
   - 实证确认 `verify_final_clear_authorization_unlocked()` 位于所有耗时操作（健康检查、设备同步、托管流同步、状态切换、分配器统计、`get_clear_api`）之后，且其 `now = time.monotonic()` 之后到 `clear_fn()` 调用之间存在 0 次锁获取、0 次 I/O、0 次外部回调。
2. **P1-B（等待 Level 2 Stream 锁期间 TTL 到期竞态关闭）**：**生产逻辑有效（PASS），R3.1.9 测试证据缺口已在 R3.1.10 补齐**。
   - 经真实底层非阻塞锁探测代理验证：当独立线程持有真实 `threading.RLock` 且清理线程非阻塞探测 `acquire(blocking=False)` 返回 `False` 后才推进时钟至过期，持锁线程释放锁后清理线程进入 `_verify_internal_cleanup_capability_lockfree_under_l2()`，稳定抛出 `StreamAdmissionError`，Stream 保留、版本号不变、13 项后置不变量全部恢复。

## 3. 上轮发现的两个证据缺口处置结果

| 缺口编号 | 问题描述 | 根因定性 | R3.1.10 处置结果 |
|---|---|---|---|
| Gap-1 | R3.1.9 `test_stream_lock_ttl_race.py` 在调用原始 `hold()` 之前设置等待事件，未证明真实底层锁竞争 | 测试证据不足（非生产漏洞） | 已重构为真实非阻塞探测代理（`acquire(blocking=False) == False` -> `CONTENDED_LOCK_CONFIRMED` -> 真实阻塞获取），并升级 `suite_10` |
| Gap-2 | `verify_final_clear_authorization_unlocked()` 文档声称“ZERO lock acquisitions”，实际调用 `is_corrupted`/`state` 获取 2 次 Level 2 锁 | 文档不准确 + 静态审计粗粒度（非锁序漏洞） | 采纳方案一：保留安全 `L1 -> L2` 锁读，修正 docstring，新增运行时 C1 测试并升级 AST 结构审计器 |

## 4. 新发现 P1/P2 问题核查

本次独立审查在 R3.1.9 生产逻辑中**未发现新的 P1 或 P2 安全漏洞**。
