from types import SimpleNamespace

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm_ext.telemetry_scheduler import TelemetryScheduler


def make_test_config(
    num_kvcache_blocks: int = 32,
    kvcache_block_size: int = 16,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 64,
    eos: int = 999999,
):
    Sequence.block_size = kvcache_block_size
    return SimpleNamespace(
        num_kvcache_blocks=num_kvcache_blocks,
        kvcache_block_size=kvcache_block_size,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos=eos,
    )


def run_simulated_engine(scheduler: TelemetryScheduler) -> None:
    while not scheduler.is_finished():
        seqs, is_prefill = scheduler.schedule()
        fake_tokens = [42 + i for i in range(len(seqs))]
        scheduler.postprocess(seqs, fake_tokens, is_prefill)


def test_prefix_caching_reuses_shared_system_prompt_blocks():
    cfg = make_test_config(num_kvcache_blocks=32, kvcache_block_size=16)
    sched = TelemetryScheduler(cfg, policy="fcfs")

    shared_system_prefix = list(range(100, 132))  # 32 tokens = 2 full blocks
    seq1 = Sequence(shared_system_prefix + [1, 2, 3], SamplingParams(max_tokens=2))
    seq2 = Sequence(shared_system_prefix + [4, 5, 6], SamplingParams(max_tokens=2))

    # Run seq1 first so its 2 prefix blocks are hashed and cached in BlockManager
    sched.add(seq1)
    run_simulated_engine(sched)

    # Now run seq2 with the same 32-token system prefix
    sched.add(seq2)
    run_simulated_engine(sched)

    metrics = sched.get_metrics()
    assert metrics.cached_prefix_tokens == 32
    assert metrics.prefix_cache_hit_rate > 0.45
    assert len(sched.block_manager.used_block_ids) == 0


def test_sjf_reduces_first_token_steps_under_head_of_line_blocking():
    # Arrive: 1 huge 64-token prompt followed by 3 tiny 8-token prompts
    prompts = [
        list(range(1000, 1064)),  # 64 tokens (saturates max_num_batched_tokens=64)
        [1, 2, 3, 4, 5, 6, 7, 8],
        [11, 12, 13, 14, 15, 16, 17, 18],
        [21, 22, 23, 24, 25, 26, 27, 28],
    ]

    fcfs_sched = TelemetryScheduler(make_test_config(max_num_batched_tokens=64), policy="fcfs")
    sjf_sched = TelemetryScheduler(make_test_config(max_num_batched_tokens=64), policy="sjf")

    for p in prompts:
        fcfs_sched.add(Sequence(p, SamplingParams(max_tokens=2)))
        sjf_sched.add(Sequence(p, SamplingParams(max_tokens=2)))

    run_simulated_engine(fcfs_sched)
    run_simulated_engine(sjf_sched)

    fcfs_avg_step = sum(t.first_token_step for t in fcfs_sched.traces.values()) / 4
    sjf_avg_step = sum(t.first_token_step for t in sjf_sched.traces.values()) / 4

    assert sjf_avg_step < fcfs_avg_step
    print(f"\nAvg First-Token Step — FCFS: {fcfs_avg_step:.2f} vs SJF: {sjf_avg_step:.2f}")


def test_kv_cache_preemption_recovers_gracefully():
    cfg = make_test_config(num_kvcache_blocks=4, kvcache_block_size=16, max_num_seqs=4, max_num_batched_tokens=128)
    sched = TelemetryScheduler(cfg, policy="fcfs")

    for idx in range(3):
        sched.add(Sequence(list(range(idx * 50, idx * 50 + 16)), SamplingParams(max_tokens=5)))

    run_simulated_engine(sched)
    metrics = sched.get_metrics()

    assert metrics.preemption_count >= 1
    assert metrics.total_generated_tokens == 15
    assert len(sched.block_manager.used_block_ids) == 0
    print(f"Preemptions handled: {metrics.preemption_count}, Peak KV util: {metrics.peak_kv_utilization:.2%}")
