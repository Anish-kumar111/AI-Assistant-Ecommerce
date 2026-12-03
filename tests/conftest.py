"""Test fakes so the system can be unit-tested without a GPU or models.

These doubles honour the same async interfaces as the real LLM / vector store,
letting us test routing, the SQL safety guard and orchestration deterministically.
"""

from __future__ import annotations

import pytest


class FakeLLM:
    """Scriptable LLM double. Returns canned responses by keyword."""

    def __init__(self, responses: dict[str, str] | None = None, default: str = "ok") -> None:
        self.responses = responses or {}
        self.default = default
        self.calls: list[list[dict]] = []
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    async def chat(self, messages, **kwargs) -> str:
        self.calls.append(messages)
        last = messages[-1]["content"].lower()
        for key, val in self.responses.items():
            if key in last:
                return val
        return self.default

    async def generate(self, prompt, system=None, **kwargs) -> str:
        return await self.chat([{"role": "user", "content": prompt}], **kwargs)


class FakeStore:
    """In-memory vector store double.

    Holds plain ``docs`` (RAG) and/or ``products`` (payload dicts). For products
    it applies the same ``PayloadFilter`` semantics as Qdrant (must_match + ranges)
    so skill tests exercise real filtering logic without a live backend.
    """

    def __init__(
        self,
        docs: list[str] | None = None,
        products: list[dict] | None = None,
    ) -> None:
        self.docs = docs or []
        self.products = products or []

    async def ensure_collection(self) -> None:  # noqa: D401
        return None

    async def upsert(self, texts, metadatas=None, ids=None):
        self.docs.extend(texts)
        return ids or [f"id-{i}" for i in range(len(texts))]

    @staticmethod
    def _matches(product: dict, payload_filter) -> bool:
        if payload_filter is None:
            return True
        for key, val in payload_filter.must_match.items():
            if product.get(key) != val:
                return False
        for key, values in getattr(payload_filter, "any_match", {}).items():
            if values and product.get(key) not in values:
                return False
        for key, (gte, lte) in payload_filter.ranges.items():
            v = product.get(key)
            if v is None:
                return False
            if gte is not None and v < gte:
                return False
            if lte is not None and v > lte:
                return False
        return True

    async def search(self, query, top_k: int = 4, payload_filter=None):
        from app.vectordb.store import RetrievedDoc

        if self.products:
            matched = [p for p in self.products if self._matches(p, payload_filter)]
            return [
                RetrievedDoc(
                    id=str(p.get("id", i)),
                    text=p.get("title", ""),
                    score=0.95 - i * 0.01,
                    metadata=p,
                )
                for i, p in enumerate(matched[:top_k])
            ]

        return [
            RetrievedDoc(id=f"id-{i}", text=d, score=0.9 - i * 0.1, metadata={})
            for i, d in enumerate(self.docs[:top_k])
        ]


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_store():
    return FakeStore(docs=["Returns accepted within 30 days."])
