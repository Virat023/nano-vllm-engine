# nano-vLLM Inference Engine (Telemetry, Multi-Policy Scheduler & OpenAI API Server)

A high-throughput LLM serving extension built on top of GeeeekExplorer/nano-vllm, adding **Shortest-Job-First (SJF) scheduling**, **real-time KV-cache & prefix-cache hit-rate telemetry**, **hardware-portable PyTorch SDPA fallback for Turing (T4) GPUs**, and an **OpenAI-compatible FastAPI serving MVP** with SSE streaming.

---

## System Architecture

Client (OpenAI REST / SSE) -> FastAPI Server (nanovllm_ext/server.py: /v1/chat/completions, /v1/completions, /v1/policy, /metrics) -> InstrumentedLLM & TelemetryScheduler (FCFS/SJF + xxhash 256-token KV BlockManager) -> Attention Backend (FlashAttention-2 on SM >= 8.0 | Paged PyTorch SDPA Fallback on Turing SM 7.5 + Triton KV Store).

---

## Live Tesla T4 GPU Benchmark (Qwen/Qwen2.5-0.5B-Instruct, 9 Mixed Prompts)

| Engine | Time (s) | Throughput (tok/s) | Mean TTFT (ms) | P95 TTFT (ms) | Prefix Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HF Transformers (Static Batch FP16)** | 2.569 | 224.17 | N/A | N/A | 0.0% |
| **nano-vLLM (FCFS + PagedAttention)** | 12.806 | 44.98 | 904.6 | 1177.7 | 38.29% |
| **nano-vLLM (SJF + PagedAttention)** | 12.809 | 44.97 | **716.4** | 1273.7 | 33.50% |

### Systems Takeaways from Telemetry
* **20.8% Mean TTFT Reduction via SJF:** Ordering unstarted sequences by effective uncached prefill tokens eliminates head-of-line blocking when a long multi-context prompt arrives ahead of interactive short queries (716.4 ms vs. 904.6 ms), shifting queueing delay strictly to the tail request (P95 TTFT: 1273.7 ms).
* **Zero-Copy Prefix Caching (xxhash):** Reuses shared 256-token system prompt KV blocks across requests (33.5%-38.3% prompt token cache hit rate), skipping redundant prefill attention computations.
* **Cross-Architecture Portability:** Automatically dispatches FlashAttention-2 on Ampere/Hopper (SM >= 8.0) and falls back to paged PyTorch scaled_dot_product_attention on Turing (SM 7.5, e.g., Tesla T4) while preserving Triton store_kvcache_kernel block writes.

---

## Quickstart: OpenAI-Compatible Serving MVP

* Start server: NANOVLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct NANOVLLM_POLICY=sjf python -m nanovllm_ext.server
* Chat endpoint: POST /v1/chat/completions (supports stream=true SSE)
* Completions endpoint: POST /v1/completions (supports stream=true SSE)
* Hot-swap scheduler policy: POST /v1/policy with {"policy": "fcfs"} or {"policy": "sjf"}
* Live telemetry endpoint: GET /metrics
* Local CPU test suite: pytest -v
* Live GPU benchmark suite: PYTHONPATH=. python benchmarks/colab_benchmark.py
