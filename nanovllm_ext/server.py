import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nanovllm.sampling_params import SamplingParams


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, gt=1e-10, le=2.0)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt: str | list[str]
    temperature: float = Field(default=0.7, gt=1e-10, le=2.0)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    stream: bool = False


class PolicyUpdateRequest(BaseModel):
    policy: Literal["fcfs", "sjf"]


def _format_chat_prompt(messages: list[ChatMessage]) -> str:
    parts = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>" for m in messages]
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def create_app(engine: Any | None = None) -> FastAPI:
    state: dict[str, Any] = {"engine": engine, "lock": asyncio.Lock()}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["engine"] is None:
            from huggingface_hub import snapshot_download

            from nanovllm_ext.engine_wrapper import InstrumentedLLM

            model_id = os.getenv("NANOVLLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
            policy = os.getenv("NANOVLLM_POLICY", "sjf")
            local_dir = snapshot_download(model_id)
            state["engine"] = InstrumentedLLM(
                local_dir,
                scheduling_policy=policy,  # type: ignore[arg-type]
                enforce_eager=True,
                gpu_memory_utilization=0.75,
                max_model_len=2048,
            )
        yield
        if state["engine"] is not None and hasattr(state["engine"], "exit"):
            state["engine"].exit()

    app = FastAPI(
        title="nano-vLLM Serving MVP",
        version="0.1.0",
        description="OpenAI-compatible inference server with FCFS/SJF scheduling and KV-cache telemetry.",
        lifespan=lifespan,
    )

    def _get_engine() -> Any:
        if state["engine"] is None:
            raise HTTPException(status_code=503, detail="Inference engine not initialized")
        return state["engine"]

    async def _run_generation(prompts: list[str], temperature: float, max_tokens: int) -> tuple[list[dict], dict]:
        eng = _get_engine()
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        async with state["lock"]:
            outputs, metrics = await asyncio.to_thread(
                eng.generate_with_metrics, prompts, sp, False
            )
        return outputs, metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        eng = _get_engine()
        return {
            "status": "ok",
            "policy": getattr(eng, "scheduling_policy", "unknown"),
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        eng = _get_engine()
        m = eng.scheduler.get_metrics()
        payload = m.to_dict() if hasattr(m, "to_dict") else dict(m)
        payload["scheduling_policy"] = getattr(eng, "scheduling_policy", "unknown")
        return payload

    @app.post("/v1/policy")
    async def set_policy(req: PolicyUpdateRequest) -> dict[str, str]:
        eng = _get_engine()
        async with state["lock"]:
            eng.set_policy(req.policy)
        return {"status": "updated", "scheduling_policy": req.policy}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> Any:
        prompts = [req.prompt] if isinstance(req.prompt, str) else req.prompt
        outputs, telemetry = await _run_generation(prompts, req.temperature, req.max_tokens)
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def event_stream() -> AsyncGenerator[str, None]:
                text = outputs[0]["text"]
                for token_piece in text.split(" "):
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req.model,
                        "choices": [{"text": token_piece + " ", "index": 0, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                done_chunk = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": req.model,
                    "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
            "choices": [
                {"text": out["text"], "index": i, "finish_reason": "stop"}
                for i, out in enumerate(outputs)
            ],
            "telemetry": telemetry,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        prompt = _format_chat_prompt(req.messages)
        outputs, telemetry = await _run_generation([prompt], req.temperature, req.max_tokens)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        reply = outputs[0]["text"]

        if req.stream:
            async def chat_stream() -> AsyncGenerator[str, None]:
                for piece in reply.split(" "):
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": piece + " "}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                end_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(chat_stream(), media_type="text/event-stream")

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "telemetry": telemetry,
        }

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("nanovllm_ext.server:app", host="0.0.0.0", port=8000, reload=False)
