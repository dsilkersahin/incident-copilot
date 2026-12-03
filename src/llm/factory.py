from __future__ import annotations

from src import config
from src.llm.base import LLM

DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b-instruct",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-4-5",
    "hf": "google/flan-t5-large",
}


def get_llm(provider: str | None = None, model: str | None = None) -> LLM:
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; choose one of {sorted(DEFAULT_MODELS)}")
    model = model or config.LLM_MODEL or DEFAULT_MODELS[provider]
    kwargs = dict(model=model, temperature=config.LLM_TEMPERATURE, max_tokens=config.LLM_MAX_TOKENS)

    if provider == "ollama":
        from src.llm.providers import OllamaLLM

        return OllamaLLM(host=config.OLLAMA_HOST, timeout=config.LLM_TIMEOUT_S, **kwargs)
    if provider == "openai":
        from src.llm.providers import OpenAILLM

        return OpenAILLM(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            timeout=config.LLM_TIMEOUT_S,
            **kwargs,
        )
    if provider == "anthropic":
        from src.llm.providers import AnthropicLLM

        return AnthropicLLM(api_key=config.ANTHROPIC_API_KEY, timeout=config.LLM_TIMEOUT_S, **kwargs)

    from src.llm.hf_local import HFLocalLLM

    return HFLocalLLM(**kwargs)
