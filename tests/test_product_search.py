"""Product Search skill unit tests (no GPU / no Qdrant)."""

from __future__ import annotations

import pytest

from app.orchestrator.router import SkillRouter
from app.skills import CodingSkill, ProductSearchSkill, RAGSkill, SQLSkill
from app.skills.base import SkillContext
from tests.conftest import FakeLLM, FakeStore

# Async tests are auto-detected (asyncio_mode = "auto"); no module-level mark so the
# sync filter-parsing tests aren't flagged.


# A small catalog mirroring the seeded data shape.
CATALOG = [
    {"id": "LAP-001", "title": "HP Pavilion 15", "brand": "HP", "category": "laptop",
     "price_inr": 58990, "rating": 4.2, "num_ratings": 1843, "in_stock": True,
     "ram_gb": 16, "storage_gb": 512, "processor": "Intel Core i5-1335U"},
    {"id": "LAP-003", "title": "ASUS Vivobook 15", "brand": "ASUS", "category": "laptop",
     "price_inr": 39990, "rating": 4.1, "num_ratings": 3902, "in_stock": True,
     "ram_gb": 8, "storage_gb": 512, "processor": "Intel Core i3-1215U"},
    {"id": "LAP-005", "title": "Dell Inspiron 15", "brand": "Dell", "category": "laptop",
     "price_inr": 62490, "rating": 4.0, "num_ratings": 980, "in_stock": True,
     "ram_gb": 16, "storage_gb": 512, "processor": "Intel Core i5-1334U"},
    {"id": "LAP-007", "title": "Acer Aspire 7", "brand": "Acer", "category": "laptop",
     "price_inr": 64990, "rating": 4.3, "num_ratings": 2210, "in_stock": True,
     "ram_gb": 16, "storage_gb": 512, "processor": "AMD Ryzen 5 7535HS"},
    {"id": "PHN-001", "title": "Samsung Galaxy M35 5G", "brand": "Samsung",
     "category": "smartphone", "price_inr": 18999, "rating": 4.2, "num_ratings": 8830,
     "in_stock": True, "ram_gb": 8, "storage_gb": 128, "processor": "Exynos 1380"},
]


# ── Filter extraction ──────────────────────────────────────────
def test_extracts_filters_from_example_query():
    f = ProductSearchSkill._extract_filters("Show me laptops under ₹60,000 with 16GB RAM")
    assert f.category == "laptop"
    assert f.max_price == 60000
    assert f.min_ram_gb == 16


@pytest.mark.parametrize(
    "text,expected",
    [
        ("phones below 25k", 25000),
        ("laptop under rs 60,000", 60000),
        ("anything upto ₹1.5 lakh", 150000),
        ("show me headphones under 3000", 3000),
    ],
)
def test_price_parsing_variants(text, expected):
    assert ProductSearchSkill._extract_filters(text).max_price == expected


def test_extracts_brand_and_stock_and_rating():
    f = ProductSearchSkill._extract_filters("Lenovo laptops in stock with 4+ rating")
    assert f.brands == ["Lenovo"]
    assert f.in_stock_only is True
    assert f.min_rating == 4.0


def test_two_brand_comparison_keeps_both_brands():
    # Regression: a comparison must keep BOTH brands (ordered by appearance),
    # not collapse to whichever appears first in the brand dictionary.
    f = ProductSearchSkill._extract_filters(
        "compare Acer Aspire 7 and ASUS Vivobook 15 price"
    )
    assert f.brands == ["Acer", "ASUS"]
    pf = f.to_payload_filter()
    assert pf.any_match.get("brand") == ["Acer", "ASUS"]
    assert "brand" not in pf.must_match


def test_ram_not_confused_with_storage():
    # "512GB SSD" must not be read as RAM; only "16GB RAM" should.
    f = ProductSearchSkill._extract_filters("laptop with 512GB SSD and 16GB RAM")
    assert f.min_ram_gb == 16


# ── Payload filter mapping ─────────────────────────────────────
def test_payload_filter_mapping():
    f = ProductSearchSkill._extract_filters("laptops under 60000 with 16GB RAM")
    pf = f.to_payload_filter()
    assert pf.must_match["category"] == "laptop"
    assert pf.ranges["price_inr"] == (None, 60000)
    assert pf.ranges["ram_gb"] == (16, None)


# ── End-to-end run against the fake store ──────────────────────
async def test_run_returns_only_matching_products():
    llm = FakeLLM(default="Here are the best matches for you.")
    store = FakeStore(products=CATALOG)
    skill = ProductSearchSkill(llm=llm, store=store)

    ctx = SkillContext(query="Show me laptops under ₹60,000 with 16GB RAM", request_id="p1")
    result = await skill.run(ctx)

    assert result.skill == "product_search"
    assert "vector_search" in result.tools_used and "product_db" in result.tools_used
    ids = {p["id"] for p in result.metadata["products"]}
    # HP Pavilion (58990/16GB) matches; Dell (62490) over budget; ASUS (8GB) too little RAM;
    # phone is wrong category.
    assert ids == {"LAP-001"}
    assert result.metadata["match_count"] == 1


async def test_compare_two_brands_returns_both_products():
    # The original bug: only ASUS came back. Both brands must now be retrieved.
    llm = FakeLLM(default="Here's a comparison.")
    store = FakeStore(products=CATALOG)
    skill = ProductSearchSkill(llm=llm, store=store)

    ctx = SkillContext(
        query="compare Acer Aspire 7 and ASUS Vivobook 15 price", request_id="cmp1"
    )
    result = await skill.run(ctx)

    brands = {p["brand"] for p in result.metadata["products"]}
    assert {"Acer", "ASUS"} <= brands
    assert result.metadata["filters"]["brands"] == ["Acer", "ASUS"]


async def test_run_no_match_suggests_relaxing():
    skill = ProductSearchSkill(llm=FakeLLM(), store=FakeStore(products=CATALOG))
    ctx = SkillContext(query="laptops under ₹10,000 with 64GB RAM", request_id="p2")
    result = await skill.run(ctx)
    assert result.metadata["match_count"] == 0
    assert "budget" in result.answer.lower() or "filter" in result.answer.lower()


async def test_matching_products_passed_to_llm():
    llm = FakeLLM(default="ok")
    store = FakeStore(products=CATALOG)
    skill = ProductSearchSkill(llm=llm, store=store)
    await skill.run(SkillContext(query="laptops under 60000 with 16GB RAM", request_id="p3"))
    # The product payload must reach the LLM prompt (grounding).
    assert "HP Pavilion 15" in llm.calls[-1][-1]["content"]


async def test_router_routes_example_to_product_search():
    llm = FakeLLM()
    skills = {
        "product_search": ProductSearchSkill(llm=llm, store=FakeStore(products=CATALOG)),
        "rag": RAGSkill(llm=llm, store=FakeStore()),
        "sql": SQLSkill(llm=llm),
        "coding": CodingSkill(llm=llm),
    }
    router = SkillRouter(skills, llm=llm)
    decision = await router.route("Show me laptops under ₹60,000 with 16GB RAM")
    assert decision.skill == "product_search"
    assert decision.method == "lexical"  # single keyword match, no LLM needed
