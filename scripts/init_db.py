"""Create + seed the transactional tables of the demo ecommerce DB.

Owns ``customers`` and ``orders`` only. The product catalog (``products``, with
stock counts) is owned by ``seed_products.py`` — orders here reference REAL
product ids and prices from data/products.json so every table is consistent:

    customers (id) ──< orders (customer_id, product_id) >── products (id)

Usage:  python scripts/init_db.py   (run seed_products.py too for the catalog)
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("ECOMMERCE_DB", "ecommerce.db"))

SCHEMA = """
-- Drop legacy/changed tables so re-runs migrate cleanly:
--   * old 'orders' had a 6-column schema (no product_id),
--   * 'inventory' is retired — stock now lives on products.units_in_stock.
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS inventory;

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY, name TEXT, email TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    product_id TEXT,
    quantity INTEGER,
    unit_price_inr REAL,
    total_inr REAL,
    status TEXT,
    tracking_number TEXT,
    ordered_at TEXT
);
"""

CUSTOMERS = [
    (1, "Asha Rao", "asha@example.com"),
    (2, "Liam Chen", "liam@example.com"),
    (3, "Meera Nair", "meera@example.com"),
]

# (id, customer_id, product_id, qty, unit_price, total, status, tracking, ordered_at)
# product_id + unit_price match real rows in data/products.json.
ORDERS = [
    (1024, 1, "LAP-002", 1, 56490, 56490, "shipped", "1Z999AA10123456784", "2026-06-20"),
    (1025, 2, "PHN-002", 1, 25999, 25999, "processing", None, "2026-06-26"),
    (1026, 1, "AUD-002", 2, 1499, 2998, "delivered", "1Z999AA10987654321", "2026-06-10"),
    (1027, 3, "PHN-003", 1, 65999, 65999, "shipped", "1Z999AA10222333444", "2026-06-24"),
]


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR REPLACE INTO customers VALUES (?,?,?)", CUSTOMERS)
        conn.executemany(
            "INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?)", ORDERS
        )
        conn.commit()
        print(f"Seeded {DB_PATH.resolve()} (customers={len(CUSTOMERS)}, orders={len(ORDERS)})")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
