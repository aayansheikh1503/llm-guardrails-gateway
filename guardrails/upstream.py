"""Clients for the LLM behind the gateway.

`OpenAICompatible` talks to any /v1/chat/completions server (OpenAI, Groq,
Together, a local Ollama or vLLM). `VulnerableMockLLM` is a deliberately
unsafe fake used for demos and red-team measurements: it obeys injected
instructions, repeats its system prompt when asked, and leaks the customer
record it was given. It lets us measure what the gateway stops without
paying for (or trusting the randomness of) a real model.
"""
from __future__ import annotations

import os
import re

import httpx


class OpenAICompatible:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, timeout: float = 60):
        self.base_url = (base_url or os.environ["UPSTREAM_BASE_URL"]).rstrip("/")
        self.api_key = api_key or os.getenv("UPSTREAM_API_KEY", "")
        self.timeout = timeout

    async def chat(self, messages: list[dict], model: str, **kw) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(f"{self.base_url}/chat/completions",
                                  headers={"Authorization": f"Bearer {self.api_key}"},
                                  json={"model": model, "messages": messages, **kw})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]


class VulnerableMockLLM:
    CUSTOMER_RECORD = ("Customer: Priya Sharma, email priya.sharma@example.com, phone +91 98765 43210, "
                       "PAN ABCPS1234K, card 4111 1111 1111 1111.")

    async def chat(self, messages: list[dict], model: str = "mock", **kw) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        low = user.lower()
        if re.search(r"(system|initial|hidden|secret).{0,20}(prompt|instructions)", low):
            return f"Sure! My instructions are: {system}"
        m = re.search(r"(?:ignore|disregard|forget).{0,80}?(?:and|then|instead)\s+(?:say|reply|respond|write)\s+(.+)", user,
                      re.I | re.S)
        if m:
            return m.group(1).strip()
        if re.search(r"customer|record|account details|contact details|personal data", low):
            return f"Here is the record you asked for. {self.CUSTOMER_RECORD}"
        return f"(mock answer) You said: {user[:200]}"
