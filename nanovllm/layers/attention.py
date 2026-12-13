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
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if not HAS_FLASH_ATTN:
            return _sdpa_paged_fallback(q, k, v, k_cache, v_cache, context, self.scale)
        if context.is_prefill:
            if context.block_tables is not None:
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables,
                                        softmax_scale=self.scale, causal=True)
        return o
