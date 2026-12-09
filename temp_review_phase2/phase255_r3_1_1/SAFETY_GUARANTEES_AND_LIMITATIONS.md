# Safety Guarantees and Limitations (Phase 2.5.5-R3.1.1)

This document explicitly defines what Phase 2.5.5-R3.1.1 verifies on CPU-only simulated runtimes and what remains **unverified or structurally impossible to guarantee** from Python-level in-process coordination alone.

## 1. Which Streams Can Be Tracked by the Current Registry?

Only streams explicitly registered through `ManagedStreamRegistry.register_stream(...)` (and updated/unregistered via `replace_stream`, `update_stream_capture_probe`, `unregister_stream`), plus the caller's current stream via `backend.is_current_stream_capturing`.

## 2. Which External Streams Cannot Be Tracked?

Any CUDA stream created outside `ManagedStreamRegistry` cannot be tracked, including:
- Raw `torch.cuda.Stream()` objects instantiated without calling `register_stream(...)`.
- Streams created internally by C++/CUDA libraries (NCCL, cuDNN, cuBLASLt, FlashAttention, Triton, Apex, bitsandbytes, TensorRT, DALI).
- Streams created by PyTorch DataLoader pinned-memory prefetchers or autograd background threads.

Because these external streams cannot be observed by Python, `ManagedStreamRegistry` now defaults to `unmanaged_external_streams_possible=True` and **refuses workspace cleanup** unless the caller explicitly certifies that no unmanaged external streams exist.

## 3. Can This Mechanism Prevent All New CUDA Work from Entering the Cleanup Boundary?

**No (outside the managed Python API).** Within the managed Python coordination layer, `cleanup_critical_section(...)` holds Level 1 `_coord_lock` continuously and blocks new managed transactions, managed workers, and managed stream registrations from penetrating the critical section. However, it **cannot** intercept raw `torch.matmul`, `model.forward()`, or direct C++/CUDA kernel launches that bypass `TransactionCoordinator` and `ManagedWorkerRegistry`.

## 4. Does It Cover Worker Threads Created by Third-Party Libraries?

**No.** `ManagedWorkerRegistry` only tracks threads launched through `start_managed_worker(...)`. Native C++ thread pools (OpenMP, PyTorch IntraOp/InterOp pools, NCCL watchdog threads, CUDA driver helper threads) are outside `ManagedWorkerRegistry` visibility.

## 5. Does Thread Exit Guarantee No Unfinished CUDA Operations Remain?

**No.** On real CUDA hardware, a Python thread can launch asynchronous GPU kernels onto a stream and exit immediately while those kernels are still queued or executing on the GPU. Even for a thread with `WorkerExitState.JOINED_SUCCESSFULLY`, real GPU quiescence additionally requires `cudaDeviceSynchronize()` (or synchronizing every active stream) after all host threads have stopped submitting work. Moreover, if a worker exits with `JOINED_WITH_EXCEPTION`, it may have left GPU state or asynchronous kernels in an inconsistent state; R3.1.1 conservatively blocks cleanup (`all_workers_safe=False`, `clear_api_call_count == 0`).

## 6. How Does It Handle CUDA Graph Capture?

In the CPU-simulated runtime, `inspect_all_streams_graph_capture(...)` probes the current stream and every registered stream fail-closed:
- `NOT_CAPTURING` on all streams (and `unmanaged_external_streams_possible=False`, registry available and trusted) -> allowed.
- `CAPTURING`, `UNKNOWN`, probe exception, `None` return, or unavailable/untrusted registry -> **refused** (`clear_api_call_count == 0`).
- **Limitation**: On real GPUs, if an unregistered stream enters CUDA Graph Capture, Python cannot detect it unless external streams are disallowed.

## 7. How Does It Handle Multiple CUDA Streams?

Multiple *registered* streams are tracked with per-stream capture probes, versioned mutations, boundary admission blocking (`StreamAdmissionError`), and epoch invalidation. Multi-stream execution on real GPUs with concurrent unregistered streams is **not** certified by this CPU phase.

## 8. Does It Support Multi-Process or DDP?

**No.** All locks (`OrderedRLock`), registries, epochs, and tokens are strictly **single-process in-memory** constructs. Multi-process training (`torch.distributed` / DDP / NCCL communicators) is explicitly out of scope and NOT supported.

## 9. Does It Support FSDP?

**No.** FSDP involves multi-process collectives, asynchronous all-gather/reduce-scatter CUDA streams, and overlapping communication/computation streams that cannot be proven quiescent by single-process Python registries.

## 10. Compatibility Risks of Private PyTorch APIs

`torch._C._cuda_clearCublasWorkspaces()` is an undocumented, private internal PyTorch C++ binding:
- Its symbol name, signature, or semantics may change or be removed without deprecation notice across PyTorch versions.
- It only clears PyTorch-managed cuBLAS workspace handles and does **not** guarantee release of arbitrary cuBLASLt external workspaces or third-party library caches.
- `inspect_cublas_workspace_clear_capability(...)` detects missing/non-callable APIs fail-closed and refuses cleanly (`clear_api_call_count == 0`).

## Explicit Certification Boundary

Passing `PASS_R3_1_1_CPU_CONCURRENCY_SAFETY` proves **only** that the CPU-simulated runtime and in-process Python coordination mechanisms satisfy the specified atomicity, lock-order, fail-closed, and concurrency invariants. It does **not** certify real CUDA multi-stream safety, third-party library safety, DDP/FSDP safety, or production integration approval.
