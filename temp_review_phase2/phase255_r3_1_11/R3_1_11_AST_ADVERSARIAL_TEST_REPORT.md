# Phase 2.5.5-R3.1.11 AST 审计器恶意代码抗绕过测试报告

全部 20 项核心抗绕过样例（T01–T20）以及 3 项扩展样例（T21–T23）均通过独立 Python 源码构造并直接输入 `audit_post_gate_control_flow_source()` 验证，结果记录于 `artifacts/AST_ADVERSARIAL_RESULTS.json` 与 `logs/AST_CONTROL_FLOW_TESTS.log`。

| 编号 | 场景 | 期望 | 实测 | 期望风险分类 | 检出风险分类 | 判定 |
|---|---|---|---|---|---|---|
| T01 | Plain if calling time.sleep() | FAIL | FAIL | `IO_OPERATION` | `['IO_OPERATION']` | PASS |
| T02 | Nested if calling thread.join() | FAIL | FAIL | `LOCK_OPERATION` | `['LOCK_OPERATION']` | PASS |
| T03 | if/else with dangerous ops on both sides | FAIL | FAIL | `IO_OPERATION` | `['IO_OPERATION', 'LOCK_OPERATION']` | PASS |
| T04 | elif branch calling file I/O | FAIL | FAIL | `IO_OPERATION` | `['IO_OPERATION']` | PASS |
| T05 | Nested condition calling external callback | FAIL | FAIL | `EXTERNAL_CALLBACK` | `['EXTERNAL_CALLBACK']` | PASS |
| T06 | try block calling blocking function | FAIL | FAIL | `IO_OPERATION` | `['IO_OPERATION']` | PASS |
| T07 | finally block acquiring lock | FAIL | FAIL | `LOCK_OPERATION` | `['LOCK_OPERATION']` | PASS |
| T08 | with statement acquiring extra lock | FAIL | FAIL | `LOCK_OPERATION` | `['LOCK_OPERATION']` | PASS |
| T09 | for loop calling external execution function | FAIL | FAIL | `EXTERNAL_CALLBACK` | `['EXTERNAL_CALLBACK']` | PASS |
| T10 | while loop calling wait operation | FAIL | FAIL | `LOCK_OPERATION` | `['LOCK_OPERATION']` | PASS |
| T11 | Indirect dynamic variable call | FAIL | FAIL | `DYNAMIC_CALL` | `['EXTERNAL_CALLBACK', 'DYNAMIC_CALL']` | PASS |
| T12 | getattr dynamic method invocation | FAIL | FAIL | `DYNAMIC_CALL` | `['DYNAMIC_CALL', 'DYNAMIC_CALL']` | PASS |
| T13 | Ternary conditional expression (IfExp) calling dangerous function | FAIL | FAIL | `IO_OPERATION` | `['IO_OPERATION']` | PASS |
| T14 | Boolean short-circuit expression (BoolOp) calling dangerous function | FAIL | FAIL | `CUDA_SYNC_OPERATION` | `['CUDA_SYNC_OPERATION']` | PASS |
| T15 | Helper function with hidden blocking operation rejected fail-closed | FAIL | FAIL | `EXTERNAL_CALLBACK` | `['EXTERNAL_CALLBACK']` | PASS |
| T16 | Valid authorization failure branch returning cleanly | PASS | PASS | `None` | `[]` | PASS |
| T17 | Authorization failure branch with fall-through path to clear_fn | FAIL | FAIL | `REFUSAL_BRANCH_FALLTHROUGH` | `['REFUSAL_BRANCH_FALLTHROUGH']` | PASS |
| T18 | Clean success path with zero blocking ops invoking clear_fn immediately | PASS | PASS | `None` | `[]` | PASS |
| T19 | Lock acquisition inside gate AFTER final time.monotonic() | FAIL | FAIL | `POST_TTL_GATE_VIOLATION` | `['POST_TTL_GATE_VIOLATION']` | PASS |
| T20 | External callback inside gate AFTER final time.monotonic() | FAIL | FAIL | `POST_TTL_GATE_VIOLATION` | `['POST_TTL_GATE_VIOLATION']` | PASS |

扩展抗绕过场景（均 PASS）：
- **T21**：门控后插入 `yield 1` -> 检出 `UNSUPPORTED_CONTROL_FLOW`，fail-closed 拒绝。
- **T22**：门控前定义局部别名 `snooze = time.sleep`，门控后调用 `snooze(1)` -> 解析别名并检出 `IO_OPERATION`，拒绝。
- **T23**：授权拒绝分支 `if not final_auth["valid"]:` 内部隐藏 `time.sleep(2)` -> 检出 `REFUSAL_BRANCH_UNSAFE_OP`，拒绝。
