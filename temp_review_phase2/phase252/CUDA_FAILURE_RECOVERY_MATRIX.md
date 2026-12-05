# CUDA 故障与事务恢复设计审查矩阵 (`CUDA_FAILURE_RECOVERY_MATRIX.md`)

> **核心原则**：**CUDA OOM 与 CUDA `illegal memory access` / `device-side assert` 绝不等价！** 捕获 Python 异常**不代表** CUDA 设备上下文（context）仍然可用。一旦 CUDA runtime 进入 sticky error（毒化上下文），同进程内后续**任何** CUDA API 调用（包括回滚 `.to(device)`、`torch.cuda.empty_cache()`、`p.copy_()` 甚至 `.cpu()` 同步）都会失败或产生未定义行为，**唯一安全策略是立即锁存 `FATAL_CORRUPTED`、禁止继续回滚写入并强制终止/重启进程**，从最近已通过 SHA-256 校验的任务边界 checkpoint 冷启动恢复。

## 1. 故障分类总览（三层恢复边界）

1. **Class I — 可控进程内恢复（上下文健康）**：`AMP overflow`（Scheme B）、单步可恢复 `CUDA OOM`（仅当 `torch.cuda.synchronize()` 正常返回且已先 `zero_grad` + `empty_cache` 释放临时显存后，使用原地 `copy_` 回滚）。
2. **Class II — 必须中断任务并从任务边界 checkpoint 恢复（或用户主动中止）**：`Python KeyboardInterrupt`、`optimizer` 更新后普通 Python 异常、`GradScaler` 更新后事务失败、checkpoint 保存中断（原文件由 `os.replace` 保护）。
3. **Class III — 不可恢复 CUDA Context / 硬终止（只能重启进程）**：`CUDA illegal memory access`（`cudaErrorIllegalAddress`）、`CUDA device-side assert`（`cudaErrorAssert`）、`SIGKILL`/OOM Killer/Kaggle 超时强杀、`optimizer` 更新后异步 CUDA sticky error。

## 2. 十类故障 × 八项恢复问题审查矩阵

| # | 故障类型 | 1. 能否捕获 | 2. 能否进程内回滚 | 3. 是否只能重启进程 | 4. 是否需重载 checkpoint | 5. 会否污染 optimizer state | 6. 会否污染 Anchor/SubspaceBank | 7. 会否导致 RNG 不一致 | 8. 是否存在不可恢复 CUDA context |
|---|---|---|---|---|---|---|---|---|---|
| **1** | **CUDA OOM** (`torch.OutOfMemoryError` / `CUDA out of memory`) | **是**（`Exception` 子类，`tx_manager.py:735` 捕获） | **有条件可以**，但当前实现有缺陷：`tx_manager.py:181` `.to(dev).clone()` 双分配在低显存下极易触发**二次 OOM** → 锁存 `FATAL_CORRUPTED`（`L745`） | 否（若上下文健康且二次 OOM 未发生）；**二次 OOM 后必须重启** | **是**（`trainer.py:353-360` 对 `CLEAN_STEP_ROLLBACK` fail-closed 抛 `RecoverableStepAbort`，要求重载上一任务边界 checkpoint） | 若发生于 `opt.step()` 中途且回滚二次 OOM，**会污染**；若原地 `copy_` 回滚成功则恢复 | **否**（两库在 `trainer.py:453-458` 任务末尾更新，步内失败不会到达） | **是（`BLK-03`）**：单步事务不保存/回滚 CPU 或 CUDA RNG | **通常否**（CUDA allocator OOM 本身不毒化 context，但若伴随驱动异常需探活确认） |
| **2** | **AMP overflow**（`Inf/NaN` 梯度） | **当前未拦截**（Scheme B 未接入 `scaler.step`；Scheme A 未检 `p.grad` `isfinite`） | 正确实现下**无需回滚**（应跳过 `opt.step` 与 `scheduler.step`）；**当前代码会污染权重** | 否 | 正确实现下否；当前代码若灌入 `NaN` 权重则**必须重载** | **当前会严重污染**（`exp_avg` / `exp_avg_sq` 染 `NaN`） | 若未中止任务，任务末会污染；`trainer.py:414` 断言 `is_state_all_finite` 可拦截并中止 | **是**：forward/dropout 已推进 CUDA RNG | **否**（纯 IEEE 754 数值溢出） |
| **3** | **CUDA illegal memory access** (`cudaErrorIllegalAddress`) | **延迟/异步捕获**（表现为后续 CUDA 调用抛 `AcceleratorError` / `RuntimeError`） | **绝对不能！** CUDA context 已永久毒化，`_restore_single` 中 `.to(dev)` 会再次抛错并锁存 `FATAL_CORRUPTED` | **是（唯一安全路径）** | **是**（新进程从最近通过 SHA-256 校验的 checkpoint 重启） | **是**（设备内存不可信） | **否**（磁盘旧 checkpoint 与 CPU 历史锚点未受本次更新，但建议丢弃当前进程全部内存状态） | **是**（进程丢弃） | **是（Sticky Error，不可恢复！）** |
| **4** | **CUDA device-side assert** (`cudaErrorAssert`，如 embedding 越界或 label 非法) | **延迟/异步捕获**（同上） | **绝对不能！** CUDA context 已永久毒化 | **是（唯一安全路径）** | **是**（先修复越界数据/配置，再新进程重载） | **是**（设备内存不可信） | **否**（未到任务末尾，但进程状态不可信） | **是** | **是（Sticky Error，不可恢复！）** |
| **5** | **Python `KeyboardInterrupt`** (`SIGINT`) | **是**（`tx_manager.py:735` 用 `except BaseException` 捕获，且 `L756-758` **绝不吞掉**，回滚后重新 `raise`） | **CPU 可回滚；GPU 有条件可回滚**（若中断期间用户再次按 Ctrl-C，可能触发二次中断并锁存 `FATAL`） | 视调用方而定（建议退出进程） | **是**（单任务未完成，重新跑当前任务） | 若回滚完成则否；若回滚被二次 `SIGINT` 打断则**是** | **否**（未到任务末尾） | **是**（CUDA/CPU RNG 已推进，需从任务 checkpoint 恢复） | **通常否**（除非打断 C 扩展关键段） |
| **6** | **进程被强制终止**（`SIGKILL` / Linux OOM Killer / Kaggle 12h 超时 / 断电） | **否**（无法捕获） | **否** | **是（进程已死）** | **是**（从最近完整 `os.replace` 落盘的 checkpoint 重启） | 仅内存丢失，不影响已落盘 checkpoint | 若在 `trainer.py:453` 后、`save_task_checkpoint` 落盘前强杀，则当任务成果丢失，旧任务 checkpoint 完整 | 无（新进程按 checkpoint 恢复，**但缺 CUDA RNG `BLK-03`**） | 进程已结束，新进程获得全新 context |
| **7** | **Checkpoint 保存中断**（磁盘满 / IO 错误 / `SIGINT` / `SIGKILL`） | 除 `SIGKILL` 外**可捕获**（`checkpoint.py:836` `except BaseException` 清理 `.tmp.<pid>`） | **原子保护**：写 `.tmp.<pid>` → `flush` → `os.fsync` → `os.replace`（`L829-835`）；**未 fsync 父目录**（断电极端场景需注意） | 若因 `SIGKILL` 则是；IO 错误可记录后中止 | **保留旧 checkpoint**（新任务未覆盖旧文件）；若 `SIGKILL` 遗留 `.tmp.<pid>` 需重启时清理 | **否**（保存为只读序列化） | **否** | **否** | **否** |
| **8** | **CPU / GPU 复制中断**（H2D/D2H 时异常或 `SIGINT` 或 OOM） | 视错误类型（OOM/`SIGINT` 可捕获；PCIe 硬件错误/sticky CUDA error 不可恢复） | 若发生在 `SNAPSHOT`（`L487`）：权重未改，安全中止；若发生在 `WRITEBACK`（`L605`）或 `LOAD`（`L1079`）：`try/except` 触发全量回滚 | 若因 sticky CUDA error 或回滚失败则是 | **是** | 若发生在 `adamw_sync.py:184` 回写 `exp_avg` 中途且回滚成功则否；回滚失败则**是** | **否** | **是**（单步 RNG 未保存） | 视底层错误（普通 OOM 否；CUDA illegal/hardware error 是） |
| **9** | **`optimizer` 更新后发生 CUDA 异步错误** | **当前存在逃逸风险（`BLK-04`）**：`Task 0` / `use_m5=False` 下 `opt.step()` 后无 `torch.cuda.synchronize()`，错误可能在 `execute_step()` 返回**之后**才抛出！ | 若错误为 sticky CUDA error：**不能**；若已逃逸 `execute_step()` 边界：当前代码**根本不会触发回滚**！ | **若为 sticky error 必须重启** | **是** | **是**（`opt.step()` 已部分/全部执行，若逃逸则无回滚） | 若错误延迟到下一微批或任务末，可能损坏当任务状态（但任务末 `.cpu()` 会提前引爆错误） | **是** | **高概率是**（内核非法访问/断言） |
| **10** | **`GradScaler` 更新后发生事务失败**（`tx_manager.py:705-714`） | **是**（`tx_manager.py:735` 捕获） | **CPU Mock 可回滚；真实 CUDA `GradScaler` 存在隐患（`BLK-02`）**：`L384` `load_state_dict` 恢复 `_scale`/`_growth_tracker`，但**不重置 `_per_optimizer_states`**；若失败发生在 `unscale_()` 后、`update()` 前，下一步必报 `already called unscale_()` | 否（上下文健康），但未修补 `_per_optimizer_states` 前同进程重用 `scaler` 必崩 | **是**（`CLEAN_STEP_ROLLBACK` fail-closed） | 权重与 `opt.state` 回滚后一致（若无二次 OOM） | **否** | **是**（单步 RNG 未保存） | **否** |

## 3. 当前 `tx_manager.py` 在 CUDA 下的四个具体设计缺口

1. **未区分可恢复异常与 CUDA context 毒化异常（`BLK-04`）**：`tx_manager.py:735` 对所有 `BaseException` 一律执行 `_restore_all_best_effort`，在面对 `cudaErrorIllegalAddress` / `cudaErrorAssert` / `cudaErrorHardwareStackError` / `cudaErrorLaunchFailure` 时会徒劳发起数百次必定失败的 CUDA copy 调用并掩盖原始根因异常。
2. **非 M5 路径缺少同步栅栏（`BLK-04`）**：`tx_manager.py:538-547`（`if not ancs: continue`）与 `use_m5=False` 在 `opt.step()` 后直接推进 `scheduler.step()` 并 `return`，未执行 `torch.cuda.synchronize()`。
3. **OOM 触发回滚前未释放临时梯度与缓存（`BLK-05`）**：`finally:` 中的 `opt.zero_grad(set_to_none=True)`（`tx_manager.py:771`）位于 `except:` 回滚块（`L738`）**之后**执行！也就是说，发生 OOM 时程序在**仍然占着 `44.19 MiB` 梯度 + 碎片缓存**的情况下去执行带双分配的 `_clone_to_device` 回滚，人为增大了二次 OOM 概率！
4. **父目录 `fsync` 缺失（低风险加固项）**：`checkpoint.py:834-835` 对临时文件执行了 `os.fsync(f.fileno())` 后 `os.replace(tmp_path, path)`，但未对 `path.parent` 目录 fd 执行 `fsync`（仅在宿主机掉电时存在目录项回退风险，进程崩溃无影响）。

## 4. 保守故障恢复策略（Pre-Pilot 整改目标）

```text
异常捕获 (step_exc)
  │
  ├─► 是否属于 Fatal/Sticky CUDA 错误 (keywords: illegal memory access /
  │   device-side assert / unspecified launch failure / ecc / hardware error)？
  │     YES ──► 立即 _latch_fatal()，跳过一切 CUDA 回滚调用，保留原始异常栈，
  │             raise FatalCudaContextError（要求外部 runner 重启进程 + 重载 checkpoint）
  │
  ├─► 是否为 torch.OutOfMemoryError / CUDA OOM？
  │     YES ──► 1) 立即 opt.zero_grad(set_to_none=True) + gc.collect() + torch.cuda.empty_cache()
  │             2) 探活: torch.cuda.synchronize()（失败则立即转入 Sticky Fatal 分支）
  │             3) 使用原地 dst.copy_(src)（零新分配）恢复参数与 opt.state
  │             4) 恢复 scheduler / pg_lrs / scaler（含清理 _per_optimizer_states）
  │             5) 校验失败 → _latch_fatal()；校验成功 → CLEAN_STEP_ROLLBACK + RecoverableStepAbort
  │
  └─► 其他 Exception / BaseException（如 KeyboardInterrupt）
        ──► 原地 copy_ 回滚 + 复位 _per_optimizer_states + 重新 raise BaseException
```
