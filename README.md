# nano-vLLM Inference Engine (Telemetry, Multi-Policy Scheduler & T4 Portability)

A high-throughput LLM serving extension built on top of GeeeekExplorer/nano-vllm, adding **Shortest-Job-First (SJF) scheduling**, **real-time KV-cache & prefix-cache hit-rate telemetry**, **hardware-portable PyTorch SDPA fallback for Turing (T4) GPUs**, and an automated **GPU benchmarking suite**.

---

## Live Tesla T4 GPU Benchmark (`Qwen/Qwen2.5-0.5B-Instruct`, 9 Mixed Prompts)

| Engine | Time (s) | Throughput (tok/s) | Mean TTFT (ms) | P95 TTFT (ms) | Prefix Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HF Transformers (Static Batch FP16)** | 2.603 | 221.28 | N/A | N/A | 0.0% |
| **nano-vLLM (FCFS + PagedAttention)** | 12.736 | 45.23 | 905.4 | 1178.3 | 38.29% |
| **nano-vLLM (SJF + PagedAttention)** | 12.845 | 44.84 | **725.9** | 1289.2 | 33.50% |

### Systems Takeaways from Telemetry
* **19.8% Mean TTFT Reduction via SJF:** Ordering unstarted sequences by *effective uncached prefill tokens* (`seq.num_tokens - cached_blocks * block_size`) eliminates head-of-line blocking when a long multi-context prompt arrives ahead of interactive short queries (`725.9 ms` vs. `905.4 ms`), shifting queueing delay strictly to the tail request (`P95 TTFT: 1289.2 ms`).
* **Zero-Copy Prefix Caching (`xxhash`):** Reuses shared 256-token system prompt KV blocks across requests (`33.5%–38.3%` prompt token cache hit rate), skipping redundant prefill attention computations.
* **Cross-Architecture Portability:** Automatically dispatches FlashAttention-2 on Ampere/Hopper (`SM >= 8.0`) and falls back to paged PyTorch `scaled_dot_product_attention` on Turing (`SM 7.5`, e.g., Tesla T4) while preserving Triton `store_kvcache_kernel` block writes.

---

## Key Engineering Additions (`nanovllm_ext/`)

* **`TelemetryScheduler` (`nanovllm_ext/telemetry_scheduler.py`):** Drop-in scheduler supporting `fcfs` and `sjf` policies, tracking per-request TTFT, prefix-cache hit rates, KV-cache utilization, and preemption events (`EngineMetrics`).
* **`InstrumentedLLM` (`nanovllm_ext/engine_wrapper.py`):** Wraps `nanovllm.LLM` with `.generate_with_metrics(...)` and `.set_policy(...)`.
* **CPU-Isolated Test Suite (`tests/test_scheduler_telemetry.py`):** Verifies `xxhash` prefix block reuse, SJF vs. FCFS step latency reduction, and KV-cache preemption recovery locally on CPU via `pytest`.
