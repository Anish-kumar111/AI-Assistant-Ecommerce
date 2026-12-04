"""LLM inference layer: OpenRouter (hosted, default) or local Qwen (4-bit).

Pick the backend with ``LLM_PROVIDER=openrouter|local`` in ``.env``. Both expose the
same async ``chat`` / ``generate`` interface, so skills don't care which one runs.
"""

from __future__ import annotations

from app.llm.local_llm import LocalLLM
from app.llm.openrouter_llm import OpenRouterLLM

_llm: LocalLLM | OpenRouterLLM | None = None


def get_llm() -> LocalLLM | OpenRouterLLM:
    """Return the process-wide LLM for the configured provider."""
    global _llm
    if _llm is None:
        from app.config import get_settings

        provider = get_settings().llm_provider
        _llm = OpenRouterLLM() if provider == "openrouter" else LocalLLM()
    return _llm


__all__ = ["LocalLLM", "OpenRouterLLM", "get_llm"]
