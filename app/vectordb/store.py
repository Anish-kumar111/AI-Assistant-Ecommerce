"""Qdrant-backed vector store behind a small retrieval interface.

`VectorStore` is an abstract contract; `QdrantStore` implements it against a
Qdrant instance (``QDRANT_URL``). Keeping the abstract base means an alternative
backend can be slotted in later without touching the skills.

Two collections are used in this system (one store instance per collection):
  * the policy/FAQ knowledge base (RAG skill),
  * the product catalog (Product Search skill), whose points carry rich payloads
    (price, ram, rating, stock…) so structured filtering happens in Qdrant via
    :class:`PayloadFilter`.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.vectordb.embeddings import Embedder, get_embedder

logger = get_logger(__name__)


@dataclass(slots=True)
class RetrievedDoc:
    id: str
    text: str
    score: float
    metadata: dict


@dataclass(slots=True)
class PayloadFilter:
    """Backend-agnostic structured filter applied alongside vector search.

    ``must_match`` — exact equality on a payload field (e.g. category == "laptop").
    ``any_match``  — field -> list; payload value must be one of the list
                     (e.g. brand IN ["Acer", "ASUS"]) — used for comparisons.
    ``ranges``     — field -> (gte, lte); either bound may be None for open ranges
                     (e.g. price_inr -> (None, 60000), ram_gb -> (16, None)).
    """

    must_match: dict[str, Any] = field(default_factory=dict)
    any_match: dict[str, list[Any]] = field(default_factory=dict)
    ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not self.must_match and not self.any_match and not self.ranges


class VectorStore(ABC):
    def __init__(self, settings: Settings, embedder: Embedder, collection: str) -> None:
        self.settings = settings
        self.embedder = embedder
        self.collection = collection

    @abstractmethod
    async def ensure_collection(self) -> None: ...

    @abstractmethod
    async def upsert(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]: ...

    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int = 4,
        payload_filter: PayloadFilter | None = None,
    ) -> list[RetrievedDoc]: ...


# ── Qdrant ─────────────────────────────────────────────────────
class QdrantStore(VectorStore):
    def __init__(self, settings: Settings, embedder: Embedder, collection: str) -> None:
        super().__init__(settings, embedder, collection)
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=settings.qdrant_url)

    async def ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        def _ensure() -> None:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(
                        size=self.embedder.dimension, distance=Distance.COSINE
                    ),
                )
                logger.info("qdrant.collection_created", name=self.collection)

        await asyncio.to_thread(_ensure)

    async def upsert(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ) -> list[str]:
        from qdrant_client.models import PointStruct

        metadatas = metadatas or [{} for _ in texts]
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        vectors = await self.embedder.encode(texts)
        points = [
            PointStruct(id=i, vector=v, payload={"text": t, **m})
            for i, v, t, m in zip(ids, vectors, texts, metadatas, strict=True)
        ]
        await asyncio.to_thread(
            self.client.upsert, collection_name=self.collection, points=points
        )
        logger.info("qdrant.upserted", collection=self.collection, count=len(points))
        return ids

    @staticmethod
    def _build_filter(pf: PayloadFilter):
        from qdrant_client.models import (
            FieldCondition,
            Filter,
            MatchAny,
            MatchValue,
            Range,
        )

        must = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in pf.must_match.items()
        ]
        for key, values in pf.any_match.items():
            if values:
                must.append(FieldCondition(key=key, match=MatchAny(any=list(values))))
        for key, (gte, lte) in pf.ranges.items():
            must.append(FieldCondition(key=key, range=Range(gte=gte, lte=lte)))
        return Filter(must=must) if must else None

    async def search(
        self,
        query: str,
        top_k: int = 4,
        payload_filter: PayloadFilter | None = None,
    ) -> list[RetrievedDoc]:
        qv = (await self.embedder.encode([query]))[0]
        qfilter = (
            self._build_filter(payload_filter)
            if payload_filter and not payload_filter.is_empty()
            else None
        )
        hits = await asyncio.to_thread(
            self.client.search,
            collection_name=self.collection,
            query_vector=qv,
            limit=top_k,
            query_filter=qfilter,
        )
        return [
            RetrievedDoc(
                id=str(h.id),
                text=h.payload.get("text", ""),
                score=float(h.score),
                metadata={k: v for k, v in h.payload.items() if k != "text"},
            )
            for h in hits
        ]


_stores: dict[str, VectorStore] = {}


def get_vector_store(collection: str | None = None) -> VectorStore:
    """Return a Qdrant store for ``collection`` (defaults to the KB collection).

    One instance is cached per collection name so the RAG knowledge base and the
    product catalog can coexist without re-creating clients.
    """
    settings = get_settings()
    name = collection or settings.qdrant_collection
    if name not in _stores:
        _stores[name] = QdrantStore(settings, get_embedder(), collection=name)
        logger.info("vectorstore.selected", backend="qdrant", collection=name)
    return _stores[name]


def get_product_store() -> VectorStore:
    """Convenience accessor for the product-catalog collection."""
    return get_vector_store(get_settings().qdrant_products_collection)
