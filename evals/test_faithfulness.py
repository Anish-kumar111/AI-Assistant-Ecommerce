"""Faithfulness / groundedness of RAG answers.

For each RAG golden we seed the knowledge base with the golden context, run the
real RAG skill, then score the answer with deepeval's FaithfulnessMetric (does
the answer make claims unsupported by the retrieved context?) and
AnswerRelevancyMetric.

Run:  deepeval test run deepeval/test_faithfulness.py
"""

from __future__ import annotations

import pytest

from app.skills import RAGSkill
from app.skills.base import SkillContext
from app.vectordb import get_vector_store
from evals.datasets import GOLDENS

pytestmark = pytest.mark.asyncio

RAG_GOLDENS = [g for g in GOLDENS if g.expected_skill == "rag" and g.context]

FAITHFULNESS_THRESHOLD = 0.7
RELEVANCY_THRESHOLD = 0.7


@pytest.fixture(scope="module")
async def seeded_store():
    store = get_vector_store()
    await store.ensure_collection()
    for g in RAG_GOLDENS:
        await store.upsert(g.context, [{"golden": g.query} for _ in g.context])
    return store


@pytest.mark.parametrize("golden", RAG_GOLDENS, ids=lambda g: g.query[:40])
async def test_rag_answer_is_faithful(golden, seeded_store, judge_model):
    pytest.importorskip("deepeval")
    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    skill = RAGSkill()
    result = await skill.run(SkillContext(query=golden.query, request_id="eval-faith"))

    test_case = LLMTestCase(
        input=golden.query,
        actual_output=result.answer,
        retrieval_context=result.contexts or golden.context,
    )

    metrics = [
        FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD, model=judge_model),
        AnswerRelevancyMetric(threshold=RELEVANCY_THRESHOLD, model=judge_model),
    ]
    assert_test(test_case, metrics)
