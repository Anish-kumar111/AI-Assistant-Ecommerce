"""Build data/shop.db - the operational database behind the v1 assistant's tools.

Tables
  products  : data/products.json + extra catalog items, enriched with seller, HSN,
              GST rate, warranty, returnability and country of origin
  customers : demo customers
  orders    : demo orders with status timeline (ordered/shipped/delivered dates),
              payment method, carrier and tracking. Dates are relative to the day
              you run this script, so return-window scenarios stay realistic:
              re-run it whenever you want fresh dates.

Safe to re-run (drops and rebuilds). Usage:  python scripts/seed_shop_db.py
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(os.getenv("SHOP_DB", "data/shop.db"))
PRODUCTS_JSON = Path("data/products.json")

# category -> (hsn, gst_rate %, warranty months, returnable)
CATEGORY_META = {
    "laptop": ("8471", 18, 12, 1),
    "smartphone": ("8517", 18, 12, 1),
    "headphones": ("8518", 18, 12, 1),
    "earbuds": ("8518", 18, 6, 1),
    "power_bank": ("8507", 18, 6, 1),
    "charger": ("8504", 18, 6, 1),
    "tablet": ("8471", 18, 12, 1),
    "smartwatch": ("8517", 18, 12, 1),
    "software": ("8523", 18, 0, 0),
}
ORIGIN = {"Apple": "China", "HP": "India", "Lenovo": "China", "ASUS": "China", "Acer": "China",
          "Dell": "India", "MSI": "China", "Samsung": "India", "Redmi": "India", "Sony": "Malaysia",
          "boAt": "India", "Ambrane": "India", "Noise": "India", "Microsoft": "India"}

EXTRA_PRODUCTS = [
    {"id": "AUD-003", "title": "boAt Airdopes 141 True Wireless Earbuds", "brand": "boAt",
     "category": "earbuds", "price_inr": 1099, "mrp_inr": 4490, "rating": 4.0, "num_ratings": 9821,
     "in_stock": True, "units_in_stock": 410,
     "description": "In-ear TWS earbuds with 42 hours total playback, ENx noise cancellation for calls, "
                    "low-latency BEAST mode and IPX4 water resistance."},
    {"id": "PWR-001", "title": "Ambrane 20000mAh 22.5W Fast Charging Power Bank", "brand": "Ambrane",
     "category": "power_bank", "price_inr": 1499, "mrp_inr": 2999, "rating": 4.1, "num_ratings": 5402,
     "in_stock": True, "units_in_stock": 95,
     "description": "20000mAh lithium-polymer power bank with 22.5W fast charging, USB-C PD input/output "
                    "and two USB-A ports. BIS registered."},
    {"id": "CHG-001", "title": "Samsung 25W USB-C Travel Adapter", "brand": "Samsung", "category": "charger",
     "price_inr": 1299, "mrp_inr": 1999, "rating": 4.4, "num_ratings": 7320, "in_stock": True,
     "units_in_stock": 150,
     "description": "25W Super Fast Charging USB-C wall adapter (cable not included). BIS registered."},
    {"id": "TAB-001", "title": "Lenovo Tab M10 (3rd Gen) 4GB/64GB Wi-Fi", "brand": "Lenovo",
     "category": "tablet", "price_inr": 12999, "mrp_inr": 19999, "rating": 4.2, "num_ratings": 2110,
     "in_stock": True, "units_in_stock": 30, "ram_gb": 4, "storage_gb": 64, "storage_type": "eMMC",
     "display_inch": 10.1, "os": "Android 11",
     "description": "10.1-inch FHD tablet with Unisoc T610, 4GB RAM, 64GB storage, dual speakers and "
                    "5000mAh battery."},
    {"id": "WCH-001", "title": "Noise ColorFit Pro 5 Smartwatch", "brand": "Noise", "category": "smartwatch",
     "price_inr": 3999, "mrp_inr": 6999, "rating": 4.1, "num_ratings": 3302, "in_stock": False,
     "units_in_stock": 0, "display_inch": 1.85,
     "description": "1.85-inch AMOLED smartwatch with Bluetooth calling, SpO2 and heart-rate monitoring "
                    "and up to 7 days battery."},
    {"id": "SFT-001", "title": "Microsoft 365 Personal - 1 Year (Digital Key)", "brand": "Microsoft",
     "category": "software", "price_inr": 4899, "mrp_inr": 6199, "rating": 4.6, "num_ratings": 1288,
     "in_stock": True, "units_in_stock": 999,
     "description": "12-month subscription for 1 person: Word, Excel, PowerPoint, Outlook and 1TB "
                    "OneDrive. Delivered as a digital key by email. Non-returnable once activated."},
]

CUSTOMERS = [
    (1, "Asha Rao", "asha@example.com", "Bengaluru", "Karnataka"),
    (2, "Liam Chen", "liam@example.com", "Mumbai", "Maharashtra"),
    (3, "Meera Nair", "meera@example.com", "Kochi", "Kerala"),
    (4, "Rohan Gupta", "rohan@example.com", "New Delhi", "Delhi"),
]

# (id, customer, product, qty, status, payment, carrier, tracking, ordered_ago, shipped_ago, delivered_ago, eta_days)
# *_ago = days before today; None = not happened yet.
ORDERS = [
    ("ORD-1024", 1, "LAP-002", 1, "delivered", "UPI", "BlueDart", "BD4471920386IN", 8, 6, 3, None),
    ("ORD-1025", 2, "PHN-002", 1, "processing", "Card", None, None, 1, None, None, 4),
    ("ORD-1026", 1, "AUD-002", 2, "delivered", "COD", "Delhivery", "DL2208815533IN", 20, 18, 15, None),
    ("ORD-1027", 3, "PHN-003", 1, "shipped", "Card", "BlueDart", "BD4471988120IN", 3, 2, None, 2),
    ("ORD-1028", 4, "AUD-003", 1, "delivered", "UPI", "Ekart", "EK3390012845IN", 6, 4, 2, None),
    ("ORD-1029", 2, "LAP-008", 1, "out_for_delivery", "EMI", "BlueDart", "BD4472001467IN", 4, 2, None, 0),
    ("ORD-1030", 3, "SFT-001", 1, "delivered", "UPI", "Email", None, 1, 1, 1, None),
    ("ORD-1031", 4, "PWR-001", 1, "cancelled", "UPI", None, None, 5, None, None, None),
    ("ORD-1032", 1, "LAP-005", 1, "delivered", "Card", "Delhivery", "DL2209914471IN", 14, 12, 10, None),
]

SCHEMA = """
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS customers;
DROP TABLE IF EXISTS products;
CREATE TABLE products (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, brand TEXT, category TEXT,
    price_inr REAL, mrp_inr REAL, rating REAL, num_ratings INTEGER,
    in_stock INTEGER, units_in_stock INTEGER,
    ram_gb INTEGER, storage_gb INTEGER, storage_type TEXT, processor TEXT, gpu TEXT,
    display_inch REAL, os TEXT, description TEXT,
    seller TEXT, hsn_code TEXT, gst_rate REAL, warranty_months INTEGER,
    returnable INTEGER, country_of_origin TEXT
);
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT, state TEXT);
CREATE TABLE orders (
    id TEXT PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
    product_id TEXT REFERENCES products(id), quantity INTEGER,
    unit_price_inr REAL, total_inr REAL, status TEXT, payment_method TEXT,
    carrier TEXT, tracking_number TEXT,
    ordered_at TEXT, shipped_at TEXT, delivered_at TEXT, expected_delivery TEXT
);
CREATE INDEX idx_products_category ON products(category);
CREATE INDEX idx_products_price ON products(price_inr);
"""

PRODUCT_COLS = ["id", "title", "brand", "category", "price_inr", "mrp_inr", "rating", "num_ratings",
                "in_stock", "units_in_stock", "ram_gb", "storage_gb", "storage_type", "processor", "gpu",
                "display_inch", "os", "description", "seller", "hsn_code", "gst_rate",
                "warranty_months", "returnable", "country_of_origin"]


def _enrich(p: dict) -> dict:
    hsn, gst, warranty, returnable = CATEGORY_META[p["category"]]
    return {**p, "in_stock": int(bool(p.get("in_stock"))),
            "seller": p.get("seller") or f"{p['brand']} Authorised Store",
            "hsn_code": hsn, "gst_rate": gst, "warranty_months": warranty,
            "returnable": returnable, "country_of_origin": ORIGIN.get(p["brand"], "India")}


def main() -> None:
    today = date.today()
    ago = lambda d: (today - timedelta(days=d)).isoformat() if d is not None else None  # noqa: E731
    products = [_enrich(p) for p in json.loads(PRODUCTS_JSON.read_text(encoding="utf-8")) + EXTRA_PRODUCTS]
    prices = {p["id"]: p["price_inr"] for p in products}

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        conn.executemany(f"INSERT INTO products ({','.join(PRODUCT_COLS)}) VALUES ({','.join('?' * len(PRODUCT_COLS))})",
                         [tuple(p.get(c) for c in PRODUCT_COLS) for p in products])
        conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
        rows = []
        for oid, cid, pid, qty, status, pay, carrier, trk, o, s, d, eta in ORDERS:
            rows.append((oid, cid, pid, qty, prices[pid], prices[pid] * qty, status, pay, carrier, trk,
                         ago(o), ago(s), ago(d),
                         (today + timedelta(days=eta)).isoformat() if eta is not None else None))
        conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        print(f"Seeded {DB_PATH} - products={len(products)} customers={len(CUSTOMERS)} "
              f"orders={len(rows)} (dates relative to {today})")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
