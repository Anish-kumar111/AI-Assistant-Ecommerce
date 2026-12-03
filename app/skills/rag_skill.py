"""RAG skill — answers policy/FAQ/product questions from the knowledge base.

Pipeline: embed query -> vector search -> ground the LLM on retrieved passages.
Retrieved contexts are returned in the result so the evaluation layer can score
faithfulness / answer-relevancy against real evidence.
"""

from __future__ import annotations

from app.llm import LocalLLM, get_llm
from app.llm.prompts import RAG_SYSTEM, rag_user_prompt
from app.observability.logging import get_logger
from app.skills.base import BaseSkill, SkillContext, SkillResult
from app.vectordb import VectorStore, get_vector_store

logger = get_logger(__name__)


class RAGSkill(BaseSkill):
    name = "rag"
    keywords = (
        "policy", "return", "refund", "warranty", "shipping", "how do i",
        "how to", "faq", "account", "exchange", "cancel",
    )

    def __init__(
        self,
        llm: LocalLLM | None = None,
        store: VectorStore | None = None,
        top_k: int = 4,
    ) -> None:
        self.llm = llm or get_llm()
        self.store = store or get_vector_store()
        self.top_k = top_k

    async def run(self, ctx: SkillContext) -> SkillResult:
        docs = await self.store.search(ctx.query, top_k=self.top_k)
        contexts = [d.text for d in docs]

        if not contexts:
            answer = (
                "I couldn't find anything about that in our knowledge base. "
                "Would you like me to connect you with a human agent?"
            )
            return SkillResult(skill=self.name, answer=answer, contexts=[])

        answer = await self.llm.chat(
            [
                {"role": "system", "content": RAG_SYSTEM},
                {"role": "user", "content": rag_user_prompt(ctx.query, contexts)},
            ]
        )
        logger.info("rag.answered", retrieved=len(contexts), request_id=ctx.request_id)
        return SkillResult(
            skill=self.name,
            answer=answer,
            contexts=contexts,
            metadata={"sources": [{"id": d.id, "score": d.score} for d in docs]},
        )
