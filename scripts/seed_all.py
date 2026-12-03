"""One-shot, idempotent seeding of every datastore.

Runs the individual seeders in a safe order. Each seeder owns a disjoint set of
tables/collections, so there are no write conflicts and the whole thing is safe
to re-run:

    init_db        -> SQLite: customers, orders, inventory
    seed_products  -> SQLite: products   + Qdrant: ecommerce_products
    seed_kb        -> Qdrant: ecommerce_kb

Usage:  python scripts/seed_all.py
(Requires a running Qdrant for the vector steps.)
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import init_db  # noqa: E402
import seed_kb  # noqa: E402
import seed_products  # noqa: E402


async def main() -> None:
    print("== 1/3 init_db (customers, orders, inventory) ==")
    init_db.main()
    print("\n== 2/3 seed_products (products + Qdrant ecommerce_products) ==")
    await seed_products.main()
    print("\n== 3/3 seed_kb (Qdrant ecommerce_kb) ==")
    await seed_kb.main()
    print("\nAll datastores seeded.")


if __name__ == "__main__":
    asyncio.run(main())
