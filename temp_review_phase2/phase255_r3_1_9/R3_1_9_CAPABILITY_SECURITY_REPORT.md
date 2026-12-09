# Phase 2.5.5-R3.1.9 Capability 原子性与 24 项攻击复核报告

- **7 维强绑定延续**：`coordinator_id`、`token_id`、`epoch`、`cleanup_tx_id`、`expires_at_monotonic`、`_issuer_nonce`（常量时间比对）、以及活跃临界区/拥有者线程/状态机核验。
- **24 项攻击全量回归**（`logs/05_capability_attacks_24.log`，24/24 PASS）：临界区外调用、持锁临界区外调用、伪造对象、错误 nonce/epoch/token/coordinator、跨线程重放、退出后重放、撤销后重放、过期后重放、跨事务重放、并发双重注销、直接调用内部原子删除、伪造 `_atomic_unregister_active`/`_in_critical_section`、替换 coordinator/StreamRegistry、修改/删除受保护属性、子类继承绕过、鸭子类型绕过、锁状态伪造、动态属性注入，全部拒绝且后置状态一致。
- **新增 R3.1.9 Level 2 锁后复验防护**：确保攻击或高并发锁竞争导致的等待延迟无法绕过 TTL 失效判定。
