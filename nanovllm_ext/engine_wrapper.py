from typing import Literal

from nanovllm.llm import LLM
from nanovllm.sampling_params import SamplingParams
from nanovllm_ext.telemetry_scheduler import EngineMetrics, TelemetryScheduler


class InstrumentedLLM(LLM):
    def __init__(self, model: str, scheduling_policy: Literal["fcfs", "sjf"] = "fcfs", **kwargs):
        super().__init__(model, **kwargs)
        self.scheduling_policy = scheduling_policy
        base = self.scheduler
        cfg_proxy = type(
            "SchedulerCfg",
            (),
            {
                "max_num_seqs": base.max_num_seqs,
                "max_num_batched_tokens": base.max_num_batched_tokens,
                "eos": base.eos,
                "kvcache_block_size": base.block_size,
                "num_kvcache_blocks": len(base.block_manager.blocks),
            },
        )()
        self.scheduler = TelemetryScheduler(cfg_proxy, policy=scheduling_policy)

    def exit(self) -> None:
        if hasattr(self, "model_runner"):
            super().exit()

    def set_policy(self, policy: Literal["fcfs", "sjf"]) -> None:
        if policy not in ("fcfs", "sjf"):
            raise ValueError(f"Unsupported scheduling policy: {policy}")
        self.scheduling_policy = policy
        self.scheduler.policy = policy
        self.scheduler.block_manager.hash_to_block_id.clear()
        for block in self.scheduler.block_manager.blocks:
            block.hash = -1
            block.token_ids = []
        self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.scheduler.step_count = 0
        self.scheduler.prefill_steps = 0
        self.scheduler.decode_steps = 0
        self.scheduler.preemption_count = 0
        self.scheduler.total_prompt_tokens = 0
        self.scheduler.cached_prefix_tokens = 0
        self.scheduler.total_generated_tokens = 0
        self.scheduler.kv_utilization_samples.clear()
        self.scheduler.traces.clear()

    def generate_with_metrics(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = False,
    ) -> tuple[list[dict], EngineMetrics]:
        self.reset_telemetry()
        outputs = self.generate(prompts, sampling_params, use_tqdm=use_tqdm)
        return outputs, self.scheduler.get_metrics()
