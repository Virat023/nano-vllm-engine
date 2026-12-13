import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    HAS_FLASH_ATTN = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
except ImportError:
    flash_attn_varlen_func = None
    flash_attn_with_kvcache = None
    HAS_FLASH_ATTN = False

from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


def _gather_paged_kv(cache: torch.Tensor, block_table_row: torch.Tensor, seq_len: int) -> torch.Tensor:
    block_size = cache.size(1)
    num_needed_blocks = (seq_len + block_size - 1) // block_size
    blocks = block_table_row[:num_needed_blocks].long()
    gathered = cache[blocks].reshape(-1, cache.size(2), cache.size(3))
    return gathered[:seq_len]


def _sdpa_paged_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context,
    scale: float,
) -> torch.Tensor:
    num_heads = q.size(1)
    num_kv_heads = k_cache.size(2) if k_cache.numel() else k.size(1)
    gqa_groups = num_heads // num_kv_heads
    outputs = []

    if context.is_prefill:
        cu_q = context.cu_seqlens_q.tolist()
        cu_k = context.cu_seqlens_k.tolist()
        for i in range(len(cu_q) - 1):
            q_seq = q[cu_q[i]:cu_q[i + 1]]
            q_len = q_seq.size(0)
            k_len = cu_k[i + 1] - cu_k[i]
            if context.block_tables is not None and k_cache.numel():
                k_seq = _gather_paged_kv(k_cache, context.block_tables[i], k_len)
                v_seq = _gather_paged_kv(v_cache, context.block_tables[i], k_len)
            else:
                k_seq = k[cu_k[i]:cu_k[i + 1]]
                v_seq = v[cu_k[i]:cu_k[i + 1]]

            if gqa_groups > 1:
                k_seq = k_seq.repeat_interleave(gqa_groups, dim=1)
                v_seq = v_seq.repeat_interleave(gqa_groups, dim=1)

            q_t = q_seq.transpose(0, 1).unsqueeze(0)
            k_t = k_seq.transpose(0, 1).unsqueeze(0)
            v_t = v_seq.transpose(0, 1).unsqueeze(0)

            prefix_offset = k_len - q_len
            q_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + prefix_offset
            k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos

            out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, scale=scale)
            outputs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)
    else:
        ctx_lens = context.context_lens.tolist()
        for i, k_len in enumerate(ctx_lens):
            q_seq = q[i:i + 1]
            k_seq = _gather_paged_kv(k_cache, context.block_tables[i], k_len)
            v_seq = _gather_paged_kv(v_cache, context.block_tables[i], k_len)
            if gqa_groups > 1:
                k_seq = k_seq.repeat_interleave(gqa_groups, dim=1)
                v_seq = v_seq.repeat_interleave(gqa_groups, dim=1)

            q_t = q_seq.transpose(0, 1).unsqueeze(0)
            k_t = k_seq.transpose(0, 1).unsqueeze(0)
            v_t = v_seq.transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=scale)
            outputs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)


class Attention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self
@'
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
) * 11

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
    long_prompt = (
        SHARED_SYSTEM_PROMPT
        + ("Context block: GPU HBM3 bandwidth limits decode throughput. " * 60)
        + "\nQuestion: Summarize the bottleneck."
    )
    short_prompts = [f"{SHARED_SYSTEM_PROMPT}Question: {q}\nAnswer:" for q in USER_QUERIES]
    return [long_prompt] + short_prompts


def benchmark_hf_baseline(model_path: str, prompts: list[str], max_new_tokens: int = 64) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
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


def benchmark_nanovllm_policies(model_path: str, prompts: list[str], max_new_tokens: int = 64) -> list[dict]:
    llm = InstrumentedLLM(
        model_path,
        scheduling_policy="fcfs",
        enforce_eager=True,
        gpu_memory_utilization=0.75,
        max_model_len=2048,
        max_num_batched_tokens=1024,
    )
    sp = SamplingParams(temperature=1e-4, max_tokens=max_new_tokens)

    _ = llm.generate(prompts[:2], SamplingParams(temperature=1e-4, max_tokens=8), use_tqdm=False)
    torch.cuda.synchronize()

    policy_results = []
    for policy in ("fcfs", "sjf"):
        llm.set_policy(policy)
        t0 = time.perf_counter()
        _, metrics = llm.generate_with_metrics(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        policy_results.append({
            "engine": f"nano-vLLM ({policy.upper()} + PagedAttention)",
            "total_time_s": round(elapsed, 3),
            "generated_tokens": metrics.total_generated_tokens,
            "throughput_tok_s": round(metrics.total_generated_tokens / elapsed, 2),
            "mean_ttft_ms": metrics.mean_ttft_ms,
            "p95_ttft_ms": metrics.p95_ttft_ms,
            "prefix_cache_hit_rate": round(metrics.prefix_cache_hit_rate * 100, 2),
            "peak_kv_utilization_pct": round(metrics.peak_kv_utilization * 100, 2),
            "preemptions": metrics.preemption_count,
        })

    llm.exit()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return policy_results


def main():
    from huggingface_hub import snapshot_download

    local_model_dir = snapshot_download(MODEL_ID)
    prompts = build_mixed_workload()
    print(f"Benchmarking {len(prompts)} prompts on {torch.cuda.get_device_name(0)}...")

    results = [benchmark_hf_baseline(local_model_dir, prompts, max_new_tokens=64)]
    results.extend(benchmark_nanovllm_policies(local_model_dir, prompts, max_new_tokens=64))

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
