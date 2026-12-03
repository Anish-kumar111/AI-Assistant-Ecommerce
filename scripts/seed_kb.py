"""Seed the vector knowledge base with sample support docs.

Usage:  python scripts/seed_kb.py
Requires the embedder + a running Qdrant instance (QDRANT_URL).
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

# Make the project root importable when run as `python scripts/seed_kb.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.vectordb import get_embedder, get_vector_store  # noqa: E402

# Stable id namespace so re-running updates the same points instead of
# duplicating them (idempotent, like seed_products.py).
_ID_NS = uuid.UUID("00000000-0000-0000-0000-0000000000bb")

DOCS = [
    "Returns: items may be returned within 30 days of delivery. Opened electronics "
    "incur a 15% restocking fee. Final-sale items cannot be returned.",
    "Shipping: standard shipping arrives in 5-7 business days; express in 2 business "
    "days. Free standard shipping on orders over $50.",
    "Warranty: electronics include a 1-year limited manufacturer warranty covering "
    "defects in materials and workmanship.",
    "Account: you can reset your password from the login page via 'Forgot password'. "
    "Order history is available under My Account > Orders.",
    "Refunds: approved refunds are issued to the original payment method within 5-10 "
    "business days after we receive the returned item.",
]


async def main() -> None:
    get_embedder().load()
    store = get_vector_store()
    await store.ensure_collection()
    # Deterministic ids derived from content -> re-running is idempotent.
    ids = [str(uuid.uuid5(_ID_NS, doc)) for doc in DOCS]
    upserted = await store.upsert(
        DOCS, [{"source": "policy_handbook"} for _ in DOCS], ids=ids
    )
    print(f"Ingested {len(upserted)} documents into the knowledge base (idempotent).")


if __name__ == "__main__":
    asyncio.run(main())
