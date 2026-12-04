"""Read-only data access for products and orders (data/shop.db).

Used by both the REST endpoints (GET /products, /orders/{id}) and the agent's tools.
Safety: the connection is opened read-only (``mode=ro``) and every query is
parameterised. The model never writes SQL; it only fills typed tool arguments
that are validated here.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date

from . import config

PRODUCT_SUMMARY_COLS = ("id", "title", "brand", "category", "price_inr", "mrp_inr", "rating",
                        "num_ratings", "in_stock", "units_in_stock")
SORTS = {"price_asc": "price_inr ASC", "price_desc": "price_inr DESC",
         "rating": "rating DESC, num_ratings DESC", "relevance": "rating DESC"}
CATEGORIES = ("laptop", "smartphone", "headphones", "earbuds", "power_bank", "charger",
              "tablet", "smartwatch", "software")


class NotFound(LookupError):
    pass


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{config.SHOP_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _product_view(row: sqlite3.Row) -> dict:
    p = dict(row)
    p["in_stock"] = bool(p.get("in_stock"))
    if "returnable" in p:
        p["returnable"] = bool(p["returnable"])
    if p.get("mrp_inr") and p.get("price_inr"):
        p["discount_pct"] = round(100 * (1 - p["price_inr"] / p["mrp_inr"]))
    return {k: v for k, v in p.items() if v is not None}


def normalize_order_id(order_id: str) -> str:
    digits = re.sub(r"\D", "", order_id or "")
    if not digits:
        raise ValueError("order_id must contain digits, e.g. ORD-1024")
    return f"ORD-{digits}"


def get_product(product_id: str) -> dict:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM products WHERE id = ?",
                           ((product_id or "").strip().upper(),)).fetchone()
    if row is None:
        raise NotFound(f"product {product_id} not found")
    return _product_view(row)


def search_products(query: str | None = None, category: str | None = None, brand: str | None = None,
                    min_price: float | None = None, max_price: float | None = None,
                    min_ram_gb: int | None = None, in_stock_only: bool = False,
                    sort_by: str = "relevance", limit: int = 5) -> list[dict]:
    where, args = [], []
    if category:
        cat = category.strip().lower().replace(" ", "_")
        cat = {"laptops": "laptop", "phone": "smartphone", "phones": "smartphone",
               "mobile": "smartphone", "headphone": "headphones", "powerbank": "power_bank"}.get(cat, cat)
        where.append("category = ?")
        args.append(cat)
    if brand:
        where.append("LOWER(brand) = LOWER(?)")
        args.append(brand.strip())
    if min_price is not None:
        where.append("price_inr >= ?")
        args.append(float(min_price))
    if max_price is not None:
        where.append("price_inr <= ?")
        args.append(float(max_price))
    if min_ram_gb is not None:
        where.append("ram_gb >= ?")
        args.append(int(min_ram_gb))
    if in_stock_only:
        where.append("in_stock = 1")
    if query:
        # simple keyword match over title/description; each word must appear somewhere
        for word in re.findall(r"[\w.+-]{2,}", query.lower())[:5]:
            where.append("(LOWER(title) LIKE ? OR LOWER(description) LIKE ? OR LOWER(processor) LIKE ?)")
            args += [f"%{word}%"] * 3
    sql = (f"SELECT {', '.join(PRODUCT_SUMMARY_COLS)}, ram_gb, storage_gb, processor FROM products"
           + (f" WHERE {' AND '.join(where)}" if where else "")
           + f" ORDER BY {SORTS.get(sort_by, SORTS['relevance'])} LIMIT ?")
    args.append(max(1, min(int(limit or 5), 10)))
    with _connect() as conn:
        return [_product_view(r) for r in conn.execute(sql, args).fetchall()]


def get_order(order_id: str, today: date | None = None) -> dict:
    oid = normalize_order_id(order_id)
    with _connect() as conn:
        row = conn.execute(
            "SELECT o.*, c.name AS customer_name, p.title AS product_title, p.category, "
            "p.returnable, p.warranty_months FROM orders o "
            "JOIN customers c ON c.id = o.customer_id JOIN products p ON p.id = o.product_id "
            "WHERE o.id = ?", (oid,)).fetchone()
    if row is None:
        raise NotFound(f"order {oid} not found")
    o = dict(row)
    today = today or date.today()
    # Facts the model needs to apply the refund policy, computed here (models are bad at dates).
    if o.get("delivered_at"):
        o["days_since_delivery"] = (today - date.fromisoformat(o["delivered_at"])).days
    o["customer_first_name"] = (o.pop("customer_name") or "").split(" ")[0]  # never expose full PII
    o.pop("customer_id", None)
    o["returnable"] = bool(o.get("returnable"))
    o["today"] = today.isoformat()
    return {k: v for k, v in o.items() if v is not None}
