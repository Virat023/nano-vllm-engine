# nano-vLLM Inference Engine (Telemetry & Multi-Policy Scheduler Extension)

A high-throughput LLM serving extension built on top of [\GeeeekExplorer/nano-vllm\](https://github.com/GeeeekExplorer/nano-vllm), adding **Shortest-Job-First (SJF) scheduling**, **real-time KV-cache & prefix-cache hit-rate telemetry**, and an automated **GPU benchmarking suite** comparing PagedAttention continuous batching against static Hugging Face \	ransformers\ inference.

## Key Engineering Additions (\
anovllm_ext/\)

* **Multi-Policy Request Scheduler (\TelemetryScheduler\):** Supports **FCFS** and **SJF** queueing ordered by *effective uncached prefill tokens* (\seq.num_tokens - cached_blocks * block_size\), mitigating head-of-line blocking when long-context prompts arrive ahead of short queries.
* **Live KV-Cache & Latency Telemetry (\EngineMetrics\):** Tracks **Prefix Cache Hit Rate (%)**, **Peak & Average KV-Cache Block Utilization (%)**, **KV-Cache Preemption Events**, and per-request **Time-to-First-Token (Mean & P95 TTFT)**.
* **Drop-In Instrumented Engine (\InstrumentedLLM\):** Wraps \
anovllm.LLM\ with \.generate_with_metrics(...)\ while preserving upstream Triton kernels, FlashAttention, and CUDA Graph execution.
* **CPU-Testable Verification (\	ests/test_scheduler_telemetry.py\):** Full \pytest\ suite verifying \xxhash\ prefix-block reuse, SJF vs. FCFS TTFT reduction, and KV-cache preemption recovery locally on CPU.

## Running Local CPU Tests

\\\ash
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -e . --no-deps
uv pip install pytest numpy xxhash transformers ruff
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest -v tests/test_scheduler_telemetry.py
\\\

## Running GPU Benchmarks on Google Colab (Free T4 GPU)

\\\python
!git clone https://github.com/Virat023/nano-vllm-engine.git
%cd nano-vllm-engine
!pip install -q -e . --no-deps xxhash
!python benchmarks/colab_benchmark.py
\\\
