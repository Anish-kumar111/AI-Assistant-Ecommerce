"""OpenRouter-hosted LLM with the same interface as :class:`LocalLLM`.

OpenRouter exposes an OpenAI-compatible Chat Completions API, so the official
``openai`` SDK is pointed at ``https://openrouter.ai/api/v1``. Skills keep calling
``await llm.chat(messages, temperature=..., max_new_tokens=...)`` unchanged: switching
between local Qwen and OpenRouter is just ``LLM_PROVIDER`` in ``.env``.
"""

from __future__ import annotations

import re
import time

from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.observability.metrics import record_llm_call

logger = get_logger(__name__)

Message = dict[str, str]
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class OpenRouterLLM:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None

    # ── Lifecycle ──────────────────────────────────────────────
    def load(self) -> None:
        """Create the async client. Nothing to download; idempotent."""
        if self._client is not None:
            return
        from openai import AsyncOpenAI

        s = self.settings
        if not s.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example).")
        self._client = AsyncOpenAI(
            base_url=s.openrouter_base_url,
            api_key=s.openrouter_api_key,
            timeout=60,
            max_retries=2,
            default_headers={"X-Title": s.app_name},
        )
        logger.info("llm.ready", provider="openrouter", model=s.openrouter_model)

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    # ── Inference ──────────────────────────────────────────────
    async def chat(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if self._client is None:
            self.load()
        s = self.settings
        start = time.perf_counter()
        resp = await self._client.chat.completions.create(
            model=s.openrouter_model,
            messages=messages,
            max_tokens=max_new_tokens or s.llm_max_new_tokens,
            temperature=s.llm_temperature if temperature is None else temperature,
        )
        latency = time.perf_counter() - start
        text = _THINK_RE.sub("", resp.choices[0].message.content or "").strip()
        out_tokens = resp.usage.completion_tokens if resp.usage else 0
        record_llm_call(s.openrouter_model, generated_tokens=out_tokens, latency_s=latency)
        logger.info("llm.generated", provider="openrouter", tokens=out_tokens,
                    latency_s=round(latency, 3))
        return text

    async def generate(self, prompt: str, *, system: str | None = None, **kwargs: object) -> str:
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat(messages, **kwargs)  # type: ignore[arg-type]
