"""Shared fixtures + the local-LLM judge model for deepeval.

By default deepeval scores metrics with an OpenAI judge. Because this system is
fully local, we plug the same Qwen model in as the judge via a ``DeepEvalBaseLLM``
adapter. Set ``ESA_EVAL_JUDGE=openai`` (and OPENAI_API_KEY) to use a hosted judge
instead.

The golden dataset lives in ``deepeval/datasets.py`` so all three suites share it.
"""

from __future__ import annotations

import os

import pytest


class LocalJudge:
    """Adapter exposing the local Qwen model as a deepeval judge LLM."""

    def __init__(self) -> None:
        from app.llm import get_llm

        self._llm = get_llm()
        if not self._llm.is_loaded:
            self._llm.load()

    # deepeval calls these synchronously in some metrics.
    def load_model(self):  # noqa: D401
        return self._llm

    def generate(self, prompt: str, schema=None) -> str:
        import asyncio

        return asyncio.run(self._llm.generate(prompt, temperature=0.0))

    async def a_generate(self, prompt: str, schema=None) -> str:
        return await self._llm.generate(prompt, temperature=0.0)

    def get_model_name(self) -> str:
        return "qwen3-8b-4bit-local-judge"


@pytest.fixture(scope="session")
def judge_model():
    """Return a deepeval-compatible judge model (local by default)."""
    if os.getenv("ESA_EVAL_JUDGE", "local") == "openai":
        return None  # deepeval defaults to its OpenAI judge
    try:
        from deepeval.models.base_model import DeepEvalBaseLLM
    except Exception:  # pragma: no cover - deepeval not installed in some envs
        return None

    base = LocalJudge()

    class _Judge(DeepEvalBaseLLM):
        def load_model(self):
            return base.load_model()

        def generate(self, prompt: str, schema=None) -> str:
            return base.generate(prompt, schema)

        async def a_generate(self, prompt: str, schema=None) -> str:
            return await base.a_generate(prompt, schema)

        def get_model_name(self) -> str:
            return base.get_model_name()

    return _Judge()
