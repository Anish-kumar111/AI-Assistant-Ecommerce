"""Seed the product catalog into Qdrant (vectors + payload) and SQLite.

Reads ``data/products.json`` and:
  1. upserts each product into the Qdrant *products* collection — the embedding
     captures title/brand/specs/description for semantic search, while the full
     flat payload (price_inr, ram_gb, rating, in_stock…) enables structured
     filtering at query time;
  2. mirrors the same records into a relational ``products`` table in the SQLite
     "Product Database" so the SQL skill can answer precise inventory questions.

Usage:  python scripts/seed_products.py
Requires: a running Qdrant (QDRANT_URL) + the embedder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import uuid
from pathlib import Path

# Make the project root importable when run as `python scripts/seed_products.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.vectordb import get_embedder, get_product_store  # noqa: E402

DATA_PATH = Path("data/products.json")

# Qdrant point ids must be UUIDs/ints; derive a stable UUID from the SKU so
# re-seeding updates the same point. The human id stays in the payload.
_ID_NS = uuid.UUID("00000000-0000-0000-0000-00000000ca7a")


def _point_id(sku: str) -> str:
    return str(uuid.uuid5(_ID_NS, sku))

# Payload fields kept on each Qdrant point (everything except free-text description,
# which is folded into the embedding instead).
PAYLOAD_FIELDS = (
    "id", "title", "brand", "category", "price_inr", "mrp_inr", "rating",
    "num_ratings", "in_stock", "units_in_stock", "ram_gb", "storage_gb",
    "storage_type", "processor", "gpu", "display_inch", "os",
)

PRODUCTS_TABLE = """
-- Fully rebuilt from data/products.json on every run, so drop to pick up
-- schema changes (e.g. the units_in_stock column) cleanly.
DROP TABLE IF EXISTS products;
CREATE TABLE IF NOT EXISTS products (
    id TEXT PRIMARY KEY,
    title TEXT, brand TEXT, category TEXT,
    price_inr REAL, mrp_inr REAL, rating REAL, num_ratings INTEGER,
    in_stock INTEGER, units_in_stock INTEGER,
    ram_gb INTEGER, storage_gb INTEGER, storage_type TEXT,
    processor TEXT, gpu TEXT, display_inch REAL, os TEXT, description TEXT
);
"""


def _embedding_text(p: dict) -> str:
    """Build the text that represents a product for semantic search."""
    bits = [p["title"], f"Brand: {p['brand']}", f"Category: {p['category']}"]
    if p.get("ram_gb"):
        bits.append(f"{p['ram_gb']}GB RAM")
    if p.get("storage_gb"):
        bits.append(f"{p['storage_gb']}GB {p.get('storage_type') or 'storage'}")
    if p.get("processor"):
        bits.append(str(p["processor"]))
    bits.append(p.get("description", ""))
    return ". ".join(b for b in bits if b)


def _seed_sqlite(products: list[dict]) -> None:
    db_path = os.getenv("ECOMMERCE_DB", "ecommerce.db")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(PRODUCTS_TABLE)
        cols = [
            "id", "title", "brand", "category", "price_inr", "mrp_inr", "rating",
            "num_ratings", "in_stock", "units_in_stock", "ram_gb", "storage_gb",
            "storage_type", "processor", "gpu", "display_inch", "os", "description",
        ]
        rows = [
            tuple(
                int(p[c]) if c == "in_stock" else p.get(c)
                for c in cols
            )
            for p in products
        ]
        placeholders = ",".join("?" * len(cols))
        conn.executemany(
            f"INSERT OR REPLACE INTO products ({','.join(cols)}) VALUES ({placeholders})",
            rows,
        )
        conn.commit()
        print(f"SQLite: upserted {len(rows)} products into {db_path}")
    finally:
        conn.close()


async def _seed_qdrant(products: list[dict]) -> None:
    get_embedder().load()
    store = get_product_store()
    await store.ensure_collection()

    texts = [_embedding_text(p) for p in products]
    ids = [_point_id(p["id"]) for p in products]
    payloads = [{k: p.get(k) for k in PAYLOAD_FIELDS} for p in products]

    await store.upsert(texts, metadatas=payloads, ids=ids)
    print(
        f"Qdrant: upserted {len(ids)} products into "
        f"'{get_settings().qdrant_products_collection}'"
    )


async def main() -> None:
    products = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(products)} products from {DATA_PATH}")
    _seed_sqlite(products)
    await _seed_qdrant(products)
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
