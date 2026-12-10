# Phase 2.5.5-R3.1.11 AST 审计器 Mutation Testing 报告

基于真实生产函数 `safe_clear_cublas_workspaces_v3` 的完整源码自动注入 6 类危险变异，并对照原始合法源码执行正向验证（`artifacts/AST_MUTATION_RESULTS.json`、`logs/AST_MUTATION_TESTS.log`）：

- **原始未变异合法生产源码**：**PASS**（`baseline_legitimate_pass = True`）
- **变异检出率**：**6/6（100%）**

| 变异编号 | 审计结果 | 检出 AST 节点 | 风险分类 | 检出调用 | 审计失败理由 |
|---|---|---|---|---|---|
| `M01_if_lock` | FAIL | `Call` | `LOCK_OPERATION` | `boundary_manager._coord_lock.acquire` | Lock or thread-wait primitive 'boundary_manager._coord_lock.acquire' detected |
| `M02_nested_if_sleep` | FAIL | `Call` | `IO_OPERATION` | `time.sleep` | Blocking I/O or sleep operation 'time.sleep' detected |
| `M03_finally_callback` | FAIL | `Call` | `EXTERNAL_CALLBACK` | `external_audit_hook` | Unverified external/helper call 'external_audit_hook' rejected fail-closed |
| `M04_ternary_dynamic_call` | FAIL | `Call` | `DYNAMIC_CALL` | `getattr(...)()` | Dynamic invocation via nested call (getattr) cannot be proven non-blocking |
| `M05_post_gate_cuda_sync` | FAIL | `Call` | `CUDA_SYNC_OPERATION` | `backend.synchronize_device` | CUDA/runtime synchronization call 'backend.synchronize_device' detected |
| `M06_boolop_io` | FAIL | `Call` | `IO_OPERATION` | `open` | Blocking I/O or sleep operation 'open' detected |
