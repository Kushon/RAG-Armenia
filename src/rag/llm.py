"""Тонкая обертка над OpenAI-совместимым API.

По умолчанию это локальная Ollama. Модель и адрес меняются в .env,
код ноутбуков при этом не трогаем.
"""
import time

from openai import OpenAI

from . import config

_client = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    return _client


def chat(system: str, user: str, model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 800, json_mode: bool = False, think: bool = False) -> dict:
    """Один запрос к модели. Возвращает текст ответа, токены и задержку.

    think=False отключает режим размышлений у Qwen3.5: без этого модель
    тратит сотни скрытых токенов даже на короткий ответ (замер: 235 токенов
    и 21 с на "Столица Армении?").
    """
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if not think:
        kwargs["reasoning_effort"] = "none"
    t0 = time.perf_counter()
    resp = client().chat.completions.create(
        model=model or config.LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
    usage = resp.usage
    return {
        "text": resp.choices[0].message.content or "",
        "model": resp.model,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }
