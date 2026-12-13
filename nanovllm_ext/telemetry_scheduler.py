from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence, SequenceStatus


@dataclass
class RequestTrace:
    seq_id: int
    prompt_tokens: int
    cached_prefix_tokens: int
    arrival_step: int
    first_token_step: int | None = None
    finish_step: int | None = None
    arrival_time: float = field(default_factory=perf_counter)
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_time is None:
            return None
        return (self.first_token_time - self.arrival_time) * 1000.0

    @property
    def total_latency_ms(self) -> float | None:
        if self.finish_time is None:
            return None
        return (self.finish_time - self.arrival_time) * 1000.0


@dataclass
class EngineMetrics:
    policy: str
    total_requests: int
    total_steps: int
    prefill_steps: int
    decode_steps: int
    total_prompt_tokens: int
    cached_prefix_tokens: int
    total_generated_tokens: int
    preemption_count: int
    peak_kv_utilization: float
    avg_kv_utilization: float
    mean_ttft_ms: float
    p95_ttft_ms: float

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.total_prompt_tokens == 0:
            return 0.0
        return self.cached_prefix_tokens / self.total_prompt_tokens


class TelemetryScheduler:
    """Drop-in replacement for nano-vllm Scheduler with SJF/FCFS policies and KV-cache telemetry."""

    def __init__(self, config: Config, policy: Literal["fcfs", "sjf"] = "fcfs"):
        if policy not in ("fcfs", "sjf"):
            raise ValueError(f"Unsupported scheduling policy: {policy}")
        self.policy = policy
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.total_blocks = config.num_kvcache_blocks
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)

        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

        # Telemetry counters
        self.step_count = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.preemption_count = 0
        self.total_prompt_tokens = 0
        self.cached_prefix_tokens = 0
        self.total_generated_tokens = 0
        self.kv_utilization_samples: list[float] = []
        self.traces: dict[int, RequestTrace] = {}

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)
        self.total_prompt_tokens += seq.num_prompt_tokens
        self.traces[seq.seq_id] = RequestTrace(
            seq_id=seq.seq_id,
            prompt_tokens=seq.num_prompt_tokens,
            cached_prefix_tokens=0,
            arrival_step=self.step_count,
        )

    def _reorder_waiting_sjf(self) -> None:
        if len(self.waiting) <= 1:
            return
        # Keep in-progress chunked prefill sequences at the front; sort unallocated by effective uncached tokens
        in_progress = [s for s in self.waiting if s.block_table]
        unstarted = [s for s in self.waiting if not s.block_table]

        def effective_uncached_tokens(seq: Sequence) -> int:
            cached_blocks = self.block_manager.can_allocate(seq)
            if cached_blocks <= 0:
                return seq.num_tokens
            return max(1, seq.num_tokens - cached_blocks * self.block_size)

        unstarted.sort(key=effective_uncached_tokens)
        self.waiting = deque(in_progress + unstarted)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs: list[Sequence] = []
        num_batched_tokens = 0

        if self.policy == "sjf" and self.waiting:
            self._reorder_waiting_sjf()

        # Prefill phase
        while self.waiting and len(self.scheduled_seqs_guard(scheduled_seqs)) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_cached_blocks = 0
                num_tokens = seq.num_tokens - seq.num_cached_tokens

            if remaining < num_tokens and scheduled_seqs:
                break

            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                self.cached_prefix_tokens += seq.num_cached_tokens
                if seq.seq_id in self.traces:
                    self.traces[seq.seq_id].cached_prefix_tokens = seq.num_cached_tokens

            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            self.step_count += 1
            self.prefill_steps += 1
            self._record_kv_utilization()
            return scheduled_seqs, True

        # Decode phase
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        self.step_count += 1
        self.decode_steps += 1
        self._record_kv_utilization()
        return scheduled_seqs, False

    @staticmethod
    def scheduled_seqs_guard(seqs: list[Sequence]) -> list[Sequence]:
        return seqs

    def _record_kv_utilization(self) -> None:
        if self.total_blocks > 0:
            util = len(self.block_manager.used_block_ids) / self.total_blocks
            self.kv_utilization_samples.append(util)

    def preempt(self, seq: Sequence) -> None:
        self.preemption_count += 1
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool) -> None:
        now = perf_counter()
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue

            seq.append_token(token_id)
            self.total_generated_tokens += 1

            trace = self.traces.get(seq.seq_id)
            if trace is not None and trace.first_token_time is None:
                trace.first_token_time = now
                trace.first_token_step = self.step_count

            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                if trace is not None:
                    trace.finish_time = now
                    trace.finish_step = self.step_count

    def get_metrics(self) -> EngineMetrics:
        ttfts = sorted(t.ttft_ms for t in self.traces.values() if t.ttft_ms is not None)
        mean_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
        p95_ttft = ttfts[min(int(len(ttfts) * 0.95), len(ttfts) - 1)] if ttfts else 0.0
        peak_util = max(self.kv_utilization_samples) if self.kv_utilization_samples else 0.0
        avg_util = (
            sum(self.kv_utilization_samples) / len(self.kv_utilization_samples)
            if self.kv_utilization_samples
            else 0.0
        )

        return EngineMetrics(
            policy=self.policy,
            total_requests=len(self.traces),
            total_steps=self.step_count,
            prefill_steps=self.prefill_steps,
            decode_steps=self.decode_steps,
            total_prompt_tokens=self.total_prompt_tokens,
            cached_prefix_tokens=self.cached_prefix_tokens,
            total_generated_tokens=self.total_generated_tokens,
            preemption_count=self.preemption_count,
            peak_kv_utilization=round(peak_util, 4),
            avg_kv_utilization=round(avg_util, 4),
            mean_ttft_ms=round(mean_ttft, 3),
            p95_ttft_ms=round(p95_ttft, 3),
        )
