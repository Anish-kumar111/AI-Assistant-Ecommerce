"""Router unit tests using fakes (no GPU/model required)."""

from __future__ import annotations

import pytest

from app.orchestrator.router import SkillRouter
from app.skills import CodingSkill, RAGSkill, SQLSkill
from tests.conftest import FakeLLM, FakeStore

pytestmark = pytest.mark.asyncio


def _skills(llm, store):
    return {
        "rag": RAGSkill(llm=llm, store=store),
        "sql": SQLSkill(llm=llm),
        "coding": CodingSkill(llm=llm),
    }


async def test_lexical_fast_path_picks_single_match():
    llm = FakeLLM()
    skills = _skills(llm, FakeStore())
    router = SkillRouter(skills, llm=llm)

    decision = await router.route("What is your refund policy?")
    assert decision.skill == "rag"
    assert decision.method == "lexical"
    assert llm.calls == []  # no LLM call needed on fast-path


async def test_llm_classifier_used_when_ambiguous():
    llm = FakeLLM(responses={"": '{"skill": "coding", "confidence": 0.9, "reason": "code"}'})
    skills = _skills(llm, FakeStore())
    router = SkillRouter(skills, llm=llm)

    # Query with no / multiple keyword hits -> LLM classifier.
    decision = await router.route("Help me with this thing.")
    assert decision.skill == "coding"
    assert decision.method == "llm"


async def test_router_falls_back_on_unparseable_output():
    llm = FakeLLM(default="not json at all")
    skills = _skills(llm, FakeStore())
    router = SkillRouter(skills, llm=llm, default_skill="rag")

    decision = await router.route("ambiguous mystery request")
    assert decision.skill == "rag"
    assert decision.method == "fallback"
