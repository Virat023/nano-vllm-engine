from dataclasses import dataclass

from fastapi.testclient import TestClient

from nanovllm_ext.server import create_app


@dataclass
class _DummyMetrics:
    policy: str = "sjf"
    total_requests: int = 1
    completed_requests: int = 1
    total_prompt_tokens: int = 128
    cached_prefix_tokens: int = 64
    prefix_cache_hit_rate: float = 0.5
    total_generated_tokens: int = 16
    mean_ttft_ms: float = 42.5
    p95_ttft_ms: float = 42.5
    mean_tpot_ms: float = 8.1
    peak_kv_utilization: float = 0.25
    preemption_count: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class _DummyScheduler:
    def __init__(self) -> None:
        self.policy = "sjf"

    def get_metrics(self) -> _DummyMetrics:
        return _DummyMetrics(policy=self.policy)


class _DummyEngine:
    def __init__(self) -> None:
        self.scheduling_policy = "sjf"
        self.scheduler = _DummyScheduler()

    def set_policy(self, policy: str) -> None:
        self.scheduling_policy = policy
        self.scheduler.policy = policy

    def generate_with_metrics(self, prompts, sampling_params, use_tqdm=False):
        outputs = [{"text": f"Echo: {p[:24]}", "token_ids": [1, 2, 3]} for p in prompts]
        return outputs, self.scheduler.get_metrics()


def test_chat_completions_and_telemetry_metrics():
    client = TestClient(create_app(engine=_DummyEngine()))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["policy"] == "sjf"

    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Explain PagedAttention"}],
            "temperature": 0.1,
            "max_tokens": 32,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert "Echo:" in data["choices"][0]["message"]["content"]
    assert data["telemetry"]["prefix_cache_hit_rate"] == 0.5

    metrics = client.get("/metrics").json()
    assert metrics["mean_ttft_ms"] == 42.5


def test_streaming_sse_and_policy_switch():
    client = TestClient(create_app(engine=_DummyEngine()))

    switch = client.post("/v1/policy", json={"policy": "fcfs"})
    assert switch.status_code == 200
    assert switch.json()["scheduling_policy"] == "fcfs"

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello stream"}],
            "stream": True,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
        assert "chat.completion.chunk" in body
        assert "data: [DONE]" in body
