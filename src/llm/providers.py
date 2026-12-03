"""HTTP backends. They use plain `httpx` rather than vendor SDKs so the dependency
footprint stays small and the request shape is visible."""

from __future__ import annotations

import httpx

from src.llm.base import LLM, Message, split_system


class OllamaLLM(LLM):
    """Local models served by Ollama (https://ollama.com). Default backend.

    Setup: `ollama pull qwen2.5:7b-instruct` (or llama3.1:8b, mistral, ...).
    """

    provider = "ollama"

    def __init__(self, host: str, timeout: float = 120.0, **kw):
        super().__init__(**kw)
        self.host = host.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        try:
            r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                f"and pull the model with `ollama pull {self.model}`."
            ) from e
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAILLM(LLM):
    """OpenAI or any OpenAI-compatible endpoint (vLLM, LM Studio, Together, ...)."""

    provider = "openai"

    def __init__(self, api_key: str | None, base_url: str, timeout: float = 120.0, **kw):
        super().__init__(**kw)
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class AnthropicLLM(LLM):
    """Anthropic Messages API."""

    provider = "anthropic"

    def __init__(self, api_key: str | None, timeout: float = 120.0, **kw):
        super().__init__(**kw)
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages: list[Message]) -> str:
        system, rest = split_system(messages)
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": m.role, "content": m.content} for m in rest],
        }
        if system:
            payload["system"] = system
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            timeout=self.timeout,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")
