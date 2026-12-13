import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm.sampling_params import SamplingParams
from nanovllm_ext.engine_wrapper import InstrumentedLLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SHARED_SYSTEM_PROMPT = (
    "You are an expert distributed systems and machine learning infrastructure engineer. "
    "Analyze every technical question carefully, focusing on GPU memory bandwidth, arithmetic intensity, "
    "KV-cache paging, continuous batching, and kernel fusion. Provide concise, accurate answers.\n\n"
) * 6  # ~320 tokens -> guarantees >= 1 full 256-token KV block hit across requests

USER_QUERIES = [
    "Explain why LLM autoregressive decode is memory-bandwidth bound rather than compute bound.",
    "How does PagedAttention eliminate external KV-cache fragmentation?",
    "Compare continuous iteration-level batching against static request-level batching.",
    "Why does FlashAttention avoid materializing the N x N attention score matrix in HBM?",
    "What causes head-of-line blocking in FCFS LLM schedulers and how does SJF mitigate it?",
    "When does prefix caching save prefill FLOPs in multi-turn chat or RAG workloads?",
    "Summarize CUDA Graphs and why they speed up small-batch LLM decode steps.",
    "Explain the trade-off between tensor parallelism and pipeline parallelism across GPUs.",
]


def build_mixed_workload() -> list[str]:
    # Mix a long multi-context prompt upfront followed by shorter shared-prefix queries
    long_prompt = SHARED_SYSTEM_PROMPT + ("Context block: GPU HBM3 bandwidth limits decode throughput. " * 45) + "\nQuestion: Summarize the bottleneck."
    short_prompts = [f"{SHARED_SYSTEM_PROMPT}Question: {q}\nAnswer:" for q in USER_QUERIES]
    return [long_prompt] + short_prompts


def benchmark_hf_baseline(model_path: str, prompts: list[str], max_new_tokens: int = 64) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
    # Warmup
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    generated_tokens = int((out.shape[1] - inputs["input_ids"].shape[1]) * len(prompts))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "engine": "HF Transformers (Static Batch FP16)",
        "total_time_s": round(elapsed, 3),
        "generated_tokens": generated_tokens,
        "throughput_tok_s": round(generated_tokens / elapsed, 2),
        "mean_ttft_ms": None,
        "p95_ttft_ms": None,
        "prefix_cache_hit_rate": 0.0,
    }


def benchmark_nanovllm(model_path: str, prompts: list[str], policy: str, max_new_tokens: int = 64) -> dict:
    llm = InstrumentedLLM(
        model_path,
        scheduling_policy=policy,
        enforce_eager=True,
        gpu_memory_utilization=0.75,
        max_model_len=2048,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    # Warmup
    _ = llm.generate(prompts[:2], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _, metrics = llm.generate_with_metrics(prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "engine": f"nano-vLLM ({policy.upper()} + PagedAttention)",
        "total_time_s": round(elapsed, 3),
        "generated_tokens": metrics.total_generated_tokens,
        "throughput_tok_s": round(metrics.total_generated_tokens / elapsed, 2),
        "mean_ttft_ms": metrics.mean_ttft_ms,
        "p95_ttft_ms": metrics.p95_ttft_ms,
        "prefix_cache_hit_rate": round(metrics.prefix_cache_hit_rate * 100, 2),
        "peak_kv_utilization_pct": round(metrics.peak_kv_utilization * 100, 2),
        "preemptions": metrics.preemption_count,
    }


def main():
    from huggingface_hub import snapshot_download

    local_model_dir = snapshot_download(MODEL_ID)
    prompts = build_mixed_workload()
    print(f"Benchmarking {len(prompts)} prompts on {torch.cuda.get_device_name(0)}...")

    results = [
        benchmark_hf_baseline(local_model_dir, prompts, max_new_tokens=64),
        benchmark_nanovllm(local_model_dir, prompts, policy="fcfs", max_new_tokens=64),
        benchmark_nanovllm(local_model_dir, prompts, policy="sjf", max_new_tokens=64),
    ]

    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/results.json").write_text(json.dumps(results, indent=2))

    print("\n| Engine | Time (s) | Throughput (tok/s) | Mean TTFT (ms) | P95 TTFT (ms) | Prefix Cache Hit |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        ttft_m = f"{r['mean_ttft_ms']:.1f}" if r["mean_ttft_ms"] is not None else "N/A"
        ttft_p = f"{r['p95_ttft_ms']:.1f}" if r["p95_ttft_ms"] is not None else "N/A"
        print(
            f"| {r['engine']} | {r['total_time_s']} | {r['throughput_tok_s']} | "
            f"{ttft_m} | {ttft_p} | {r['prefix_cache_hit_rate']}% |"
        )


if __name__ == "__main__":
    main()
