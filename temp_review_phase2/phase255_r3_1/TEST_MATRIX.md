# Phase 2.5.5-R3.1 测试矩阵（TEST_MATRIX）

## 1. 单元测试套件总览（53/53 通过）

| 测试套件 | 文件路径 | 用例数 | 通过 | 失败 | 核心验证内容 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 历史 R3 CPU 预检测试 | `temp_review_phase2/phase255_r3/tests/test_workspace_clear_cpu.py` | 9 | 9 | 0 | 保持 R3 历史 CPU 单元测试完整兼容与未退化 |
| Graph Capture 三态 Fail-Closed | `tests/test_graph_capture_fail_closed.py` | 9 | 9 | 0 | False/True/缺失/抛异常/非法类型/多 Stream 捕获或未知/注册表不可信/外部 Stream，且拒绝时 `clear_api_call_count==0` |
| 工作线程 join 超时与异常 | `tests/test_worker_join_timeout.py` | 4 | 4 | 0 | 正常退出、超时存活（`WORKER_STILL_RUNNING`）、`join` 异常、线程内异常均阻断清理且 `clear_api_call_count==0` |
| 工作线程注册表与竞态 | `tests/test_worker_registry.py` | 6 | 6 | 0 | 授权前活跃线程阻止、边界内阻断新线程、未显式 join 阻止、不一致/未知状态阻止、`finally` 可靠注销 |
| 事务边界与并发变更 | `tests/test_transaction_boundary.py` | 6 | 6 | 0 | 活跃事务、空闲事务、未知状态、检查抛异常、边界内阻断新事务、发牌后事务重启吊销令牌 |
| CUDA 同步与健康门控 | `tests/test_cuda_health_gate.py` | 6 | 6 | 0 | 同步成功、同步失败、CUDA 毒化状态、探针缺失/抛异常、受管 Stream 同步失败均阻断且 `clear_api_call_count==0` |
| 授权令牌与防绕过 | `tests/test_authorization_token.py` | 6 | 6 | 0 | 无令牌/布尔 `True` 拒绝、伪造令牌拒绝、过期拒绝、复用拒绝、设备不匹配拒绝、中途吊销拒绝 |
| Workspace API 异常与分离 | `tests/test_workspace_api_failure.py` | 5 | 5 | 0 | API 缺失/不可调用/抛异常记录失败、与 `empty_cache` 严格分离、no-op 不冒充真实释放 |
| 并发清理请求互斥 | `tests/test_concurrent_clear_requests.py` | 1 | 1 | 0 | 8 线程同时竞争清理边界，`max_observed_clear_concurrency == 1` |
| R3 正常路径回归 | `tests/test_r3_regression.py` | 1 | 1 | 0 | 第一次清理 -> 重建 -> 旧令牌复用被拒 -> 新令牌第二次清理 -> 原 `8.0 MiB` 验收通过 |

## 2. 故障注入与 Mutation-Style 验证（12/12 + 3/3 通过）

| 编号 | 注入故障 / 变异场景 | 预期行为 | 底层清理调用次数 | 结果 |
| :--- | :--- | :--- | ---: | :--- |
| FI-01 | 删除 Graph Capture 检测 API | `REFUSED_GRAPH_CAPTURE_UNKNOWN` | `0` | PASS |
| FI-02 | Graph Capture 检测 API 抛异常 | `REFUSED_GRAPH_CAPTURE_UNKNOWN` | `0` | PASS |
| FI-03 | 工作线程 sleep 超过 join 超时 | `WORKER_STILL_RUNNING` | `0` | PASS |
| FI-04 | 线程注册表返回未知状态 | `REFUSED_WORKER_STATE_UNKNOWN` | `0` | PASS |
| FI-05 | 事务状态检查抛异常 | `REFUSED_TRANSACTION_NOT_IDLE` | `0` | PASS |
| FI-06 | CUDA `synchronize` 模拟失败 | `REFUSED_CUDA_SYNC_FAILED` | `0` | PASS |
| FI-07 | Workspace 清理 API 被删除 | `BLOCKED_CUBLAS_WORKSPACE_CLEAR_API_UNAVAILABLE` | `0` | PASS |
| FI-08 | Workspace 清理 API 抛异常 | `FAIL_WORKSPACE_CLEAR`（`succeeded=False`） | `1`（失败） | PASS |
| FI-09 | 清理授权在 Step 8 前中途吊销 | `REFUSED_BOUNDARY_INVALIDATED` | `0` | PASS |
| FI-10 | 边界激活期间尝试启动新工作线程 | 抛出 `WorkerAdmissionError`，原清理安全完成 | `1` | PASS |
| FI-11 | 清理完成后尝试重复使用已消费令牌 | `REFUSED_UNAUTHORIZED`（`token_already_consumed`） | `1`（第二次为 0） | PASS |
| FI-12 | 6 线程同时并发请求清理 | 互斥执行（`max_observed_clear_concurrency==1`） | 仅授权成功次数 | PASS |
| MUT-01 | 将 Graph Capture 返回值变异为非布尔字符串 | 门控拦截且 `clear_api_call_count==0` | `0` | PASS |
| MUT-02 | 将工作线程 join 结果变异为超时存活 | 门控拦截且 `clear_api_call_count==0` | `0` | PASS |
| MUT-03 | 将授权令牌变异为原始布尔 `True` | 门控拦截且 `clear_api_call_count==0` | `0` | PASS |
