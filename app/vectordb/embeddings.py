"""Sentence-transformer embeddings, loaded once and shared.

Kept separate from the vector store so the same embedder can power both ingestion
and query-time retrieval, guaranteeing dimensional consistency.
"""

from __future__ import annotations

import asyncio

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class Embedder:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        s = self.settings
        logger.info("embedder.loading", model=s.embedding_model_name)
        self._model = SentenceTransformer(
            s.embedding_model_name,
            cache_folder=s.embedding_cache_dir,
        )
        logger.info("embedder.loaded", dim=self.dimension)

    @property
    def dimension(self) -> int:
        if self._model is None:
            raise RuntimeError("Embedder not loaded.")
        return int(self._model.get_sentence_embedding_dimension())

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            raise RuntimeError("Embedder not loaded.")
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.tolist()

    async def encode(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode_sync, texts)


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
