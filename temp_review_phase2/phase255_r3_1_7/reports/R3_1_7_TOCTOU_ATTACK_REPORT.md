# Phase 2.5.5-R3.1.7 确定性 TOCTOU 与撤销竞态攻击报告

## 1. 基线漏洞对比

- **R3.1.6 复现结果**（`logs/baseline_r316_reproduction.log`）：在 `verify_internal_cleanup_capability()` 返回后、`StreamRegistry._lock` 获取前通过 `threading.Event` 确定性调度 `revoke_active_boundary()`，R3.1.6 在边界已撤销状态下仍然删除了 `s_race`（`toctou_deleted_stream_after_revocation_in_r316: true`）。
- **R3.1.7 修复验证**：原子合并校验与删除至持续持有的 Level 1 `_coord_lock` → Level 2 `StreamRegistry._lock` 后，所有 7 组确定性屏障测试与 2 组高并发 TOCTOU 压测均 100% 满足严格线性化不变量。

## 2. 7 组确定性屏障测试结果（`logs/toctou_attacks.log`，7/7 PASS）

| 编号 | 攻击场景 | 同步机制 | 预期结果 | 实测结果 |
|---|---|---|---|---|
| C3-01 | 授权撤销与 Stream 注销竞态（10 轮） | `threading.Barrier(2)` | 撤销与注销严格线性化；临界区外一律拒绝，Stream 保留 | PASS（10/10 轮撤销成功、注销拒绝、Stream 完整保留） |
| C3-02 | 临界区外使用有效 Capability | 直接调用 | 拒绝并抛 `StreamAdmissionError`，Stream 与版本号不变 | PASS |
| C3-03 | 临界区结束后重放旧 Capability | 真实 `cleanup_critical_section` 退出后 | 第一次合法删除 `s_a`；退出后重放删除 `s_b` 被拒绝且版本号不变 | PASS |
| C3-04 | 显式撤销 Boundary 后重放 Capability | `revoke_active_boundary` 后 | 拒绝并保留 Stream | PASS |
| C3-05 | 跨协调器重放（A 签发用于 B 的临界区） | 双独立 `BoundaryManager` | B 拒绝 A 的 Capability 并保留 `s_b5` | PASS |
| C3-06 | 并发双重注销竞争（1 持有者 + 4 竞争线程） | `threading.Event` | 仅持有者在 CS 内删除 1 次（版本号 +1），4 竞争线程全部拒绝，无重复删除 | PASS |
| C3-07 | 清理临界区中途并发撤销 | `threading.Event` 观测 | 撤销线程在 Level 1 `_coord_lock` 上等待至 CS 正常完成退出，无撕裂/脑裂状态；退出后重放拒绝 | PASS |

## 3. 并发压测补充验证（`logs/concurrency_stress.log`）

- `S1_toctou_revoke_vs_unregister_stress`（50 轮 × 4 线程屏障竞争）：150/150 次临界区外/竞态注销被拒绝，0 次越权删除。
- `S2_double_unregister_contention`（25 轮 × 8 竞争线程）：200/200 次竞争重放被拒绝，每次版本号精确 `+1`，零死锁、零残留线程、锁栈清空。
