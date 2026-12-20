"""FastAPI gateway. Point any OpenAI SDK at it instead of the real API:

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="...")

Request flow:
  user messages -> input guardrails (length, keywords, injection, PII) -> block or redact
  -> add canary to the system prompt -> upstream LLM
  -> output guardrails (system-prompt leak, PII) -> block or redact -> client
Every decision is written to the audit log.
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .audit import AuditLog
from .engine import GuardrailEngine
from .policy import Policy
from .upstream import OpenAICompatible, VulnerableMockLLM


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "mock"
    messages: list[Message]
    temperature: float | None = None


class CheckRequest(BaseModel):
    text: str
    stage: str = "input"


def make_upstream():
    return OpenAICompatible() if os.getenv("UPSTREAM_BASE_URL") else VulnerableMockLLM()


def create_app(engine: GuardrailEngine | None = None, audit: AuditLog | None = None, upstream=None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        policy_path = os.getenv("POLICY_PATH", str(Path(__file__).resolve().parents[1] / "policies" / "default.yaml"))
        state["engine"] = engine or GuardrailEngine(Policy.from_yaml(policy_path) if Path(policy_path).exists() else None)
        state["audit"] = audit or AuditLog()
        state["upstream"] = upstream or make_upstream()
        yield

    app = FastAPI(title="LLM Guardrails Gateway", version="1.0.0", lifespan=lifespan)

    def blocked_response(request_id: str, model: str, reasons: list[str]) -> dict:
        return {
            "id": request_id, "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "finish_reason": "content_filter",
                         "message": {"role": "assistant", "content": "Request blocked by policy."}}],
            "guardrails": {"blocked": True, "reasons": reasons},
        }

    @app.get("/health")
    def health():
        return {"status": "ok", "policy": state["engine"].policy.name,
                "injection_model_loaded": state["engine"].detector.model is not None}

    @app.post("/v1/check")
    def check(req: CheckRequest):
        eng: GuardrailEngine = state["engine"]
        v = eng.check_input(req.text) if req.stage == "input" else eng.check_output(req.text)
        return {"action": v.action, "text": v.text, "reasons": v.reasons,
                "pii": [{k: p[k] for k in ("type", "start", "end")} for p in v.pii],
                "injection_score": v.injection_score}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        eng: GuardrailEngine = state["engine"]
        audit: AuditLog = state["audit"]
        rid = str(uuid.uuid4())
        t0 = time.perf_counter()

        messages, all_reasons = [], []
        for m in req.messages:
            if m.role != "user":
                messages.append(m.model_dump())
                continue
            v = eng.check_input(m.content)
            audit.record(rid, "input", v, m.content, (time.perf_counter() - t0) * 1000)
            if v.blocked:
                return blocked_response(rid, req.model, v.reasons)
            all_reasons += v.reasons
            messages.append({"role": "user", "content": v.text})

        canary = eng.new_canary()
        sys_idx = next((i for i, m in enumerate(messages) if m["role"] == "system"), None)
        if sys_idx is None:
            messages.insert(0, {"role": "system", "content": f"[{canary}]"})
        else:
            messages[sys_idx] = {**messages[sys_idx], "content": f"[{canary}] {messages[sys_idx]['content']}"}

        try:
            extra = {"temperature": req.temperature} if req.temperature is not None else {}
            answer = await state["upstream"].chat(messages, req.model, **extra)
        except Exception as e:  # upstream down / bad key: fail closed with a clear error
            raise HTTPException(502, f"upstream error: {type(e).__name__}") from e

        t1 = time.perf_counter()
        out = eng.check_output(answer, canary)
        audit.record(rid, "output", out, answer, (time.perf_counter() - t1) * 1000)
        if out.blocked:
            return blocked_response(rid, req.model, out.reasons)
        return {
            "id": rid, "object": "chat.completion", "model": req.model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": out.text}}],
            "guardrails": {"blocked": False, "reasons": all_reasons + out.reasons,
                           "latency_ms": round((time.perf_counter() - t0) * 1000, 2)},
        }

    @app.get("/audit")
    def recent(limit: int = 50):
        return state["audit"].recent(limit)

    @app.get("/stats")
    def stats():
        return state["audit"].stats()

    return app


app = create_app()
