"""RAG skill unit tests using fakes."""

from __future__ import annotations

import pytest

from app.skills import RAGSkill
from app.skills.base import SkillContext
from tests.conftest import FakeLLM, FakeStore

pytestmark = pytest.mark.asyncio


async def test_rag_grounds_on_retrieved_context():
    llm = FakeLLM(default="Returns are accepted within 30 days. [doc:0]")
    store = FakeStore(docs=["Returns accepted within 30 days."])
    skill = RAGSkill(llm=llm, store=store)

    result = await skill.run(SkillContext(query="return policy?", request_id="t1"))
    assert result.skill == "rag"
    assert result.contexts == ["Returns accepted within 30 days."]
    # The retrieved context must be present in the prompt sent to the LLM.
    assert "30 days" in llm.calls[-1][-1]["content"]


async def test_rag_handles_empty_kb_gracefully():
    skill = RAGSkill(llm=FakeLLM(), store=FakeStore(docs=[]))
    result = await skill.run(SkillContext(query="anything", request_id="t2"))
    assert result.contexts == []
    assert "knowledge base" in result.answer.lower()
