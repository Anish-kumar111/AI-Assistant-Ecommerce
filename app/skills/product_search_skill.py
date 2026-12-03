"""Product Search skill — find, filter and compare catalog products.

Pipeline:
  1. parse structured filters from the request (budget, RAM, brand, category…),
  2. run semantic vector search in the Qdrant *products* collection **with** those
     filters applied as payload constraints (price/RAM/stock),
  3. hand the matching products to the LLM to produce a concise, grounded reply
     with prices (₹), ratings and availability.

Filter parsing is rule-based (deterministic + unit-testable), which reliably
covers requests like "laptops under ₹60,000 with 16GB RAM". The vector search
supplies semantic relevance; the payload filter supplies hard constraints.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from app.config import Settings, get_settings
from app.llm import LocalLLM, get_llm
from app.llm.prompts import PRODUCT_SEARCH_SYSTEM, product_search_user_prompt
from app.observability.logging import get_logger
from app.skills.base import BaseSkill, SkillContext, SkillResult
from app.vectordb import PayloadFilter, VectorStore, get_product_store

logger = get_logger(__name__)

# Known catalog brands for lexical brand detection.
_BRANDS = {
    "hp": "HP", "lenovo": "Lenovo", "asus": "ASUS", "acer": "Acer",
    "dell": "Dell", "msi": "MSI", "samsung": "Samsung", "apple": "Apple",
    "macbook": "Apple", "iphone": "Apple", "redmi": "Redmi", "sony": "Sony",
    "boat": "boAt", "oneplus": "OnePlus",
}

# Category synonyms -> canonical category stored in the catalog.
_CATEGORY_SYNONYMS = {
    "laptop": "laptop", "laptops": "laptop", "notebook": "laptop", "ultrabook": "laptop",
    "phone": "smartphone", "phones": "smartphone", "smartphone": "smartphone",
    "smartphones": "smartphone", "mobile": "smartphone", "mobiles": "smartphone",
    "headphone": "headphones", "headphones": "headphones", "earphone": "headphones",
    "earphones": "headphones", "earbuds": "headphones", "headset": "headphones",
}

_PRICE_NUM = r"(?:₹|rs\.?|inr)?\s*([\d][\d,]*\.?\d*)\s*(k|lakh|lakhs|cr)?"
_MAX_TRIGGERS = r"(?:under|below|less than|within|upto|up to|max|maximum|cheaper than|<=?)"
_MIN_TRIGGERS = r"(?:above|over|more than|at least|minimum|min|starting (?:at|from)|>=?)"


def _to_rupees(num: str, unit: str | None) -> float:
    val = float(num.replace(",", ""))
    mult = {"k": 1_000, "lakh": 100_000, "lakhs": 100_000, "cr": 10_000_000}.get(
        (unit or "").lower(), 1
    )
    return val * mult


@dataclass(slots=True)
class ProductFilters:
    category: str | None = None
    brands: list[str] = field(default_factory=list)
    max_price: float | None = None
    min_price: float | None = None
    min_ram_gb: int | None = None
    min_rating: float | None = None
    in_stock_only: bool = False

    def to_payload_filter(self) -> PayloadFilter:
        pf = PayloadFilter()
        if self.category:
            pf.must_match["category"] = self.category
        # One brand → hard equality; multiple → OR (so comparisons keep every brand).
        if len(self.brands) == 1:
            pf.must_match["brand"] = self.brands[0]
        elif len(self.brands) > 1:
            pf.any_match["brand"] = list(self.brands)
        if self.in_stock_only:
            pf.must_match["in_stock"] = True
        if self.max_price is not None or self.min_price is not None:
            pf.ranges["price_inr"] = (self.min_price, self.max_price)
        if self.min_ram_gb is not None:
            pf.ranges["ram_gb"] = (self.min_ram_gb, None)
        if self.min_rating is not None:
            pf.ranges["rating"] = (self.min_rating, None)
        return pf

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in (None, False, [], {})}


class ProductSearchSkill(BaseSkill):
    name = "product_search"
    keywords = (
        "show me", "find", "recommend", "suggest", "looking for", "compare",
        "cheapest", "best", "laptop", "phone", "smartphone", "headphone",
        "earbuds", "under ", "below ", "buy", "in stock",
    )

    def __init__(
        self,
        llm: LocalLLM | None = None,
        store: VectorStore | None = None,
        settings: Settings | None = None,
        top_k: int = 8,
    ) -> None:
        self.llm = llm or get_llm()
        self.store = store or get_product_store()
        self.settings = settings or get_settings()
        self.top_k = top_k

    # ── Filter parsing ─────────────────────────────────────────
    @staticmethod
    def _extract_filters(query: str) -> ProductFilters:
        q = query.lower()
        f = ProductFilters()

        # Category
        for word, canonical in _CATEGORY_SYNONYMS.items():
            if re.search(rf"\b{word}\b", q):
                f.category = canonical
                break

        # Brands — collect every mentioned brand, ordered by position in the query
        # (so "compare Acer ... and ASUS ..." keeps both, not just the first found).
        found: dict[str, int] = {}
        for token, brand in _BRANDS.items():
            m = re.search(rf"\b{token}\b", q)
            if m and brand not in found:
                found[brand] = m.start()
        f.brands = [b for b, _ in sorted(found.items(), key=lambda kv: kv[1])]

        # Max price (e.g. "under ₹60,000", "below 50k")
        m = re.search(_MAX_TRIGGERS + r"\s*" + _PRICE_NUM, q)
        if m:
            f.max_price = _to_rupees(m.group(1), m.group(2))
        # Min price (e.g. "above 40000")
        m = re.search(_MIN_TRIGGERS + r"\s*" + _PRICE_NUM, q)
        if m:
            f.min_price = _to_rupees(m.group(1), m.group(2))

        # Minimum RAM — require the word "ram" so storage (e.g. 512GB SSD) is ignored.
        m = re.search(r"(\d{1,3})\s*gb\s*ram", q) or re.search(r"ram\s*(?:of\s*)?(\d{1,3})\s*gb", q)
        if m:
            f.min_ram_gb = int(m.group(1))

        # Minimum rating (e.g. "4+ rating", "rating above 4.2", "4 star")
        m = (
            re.search(r"rating\s*(?:above|over|of|>=?)?\s*(\d(?:\.\d)?)", q)
            or re.search(r"(\d(?:\.\d)?)\s*\+?\s*(?:star|stars)", q)
            or re.search(r"(\d(?:\.\d)?)\s*\+\s*rating", q)
        )
        if m:
            f.min_rating = float(m.group(1))

        # Availability
        if re.search(r"\b(in stock|available|in-stock)\b", q):
            f.in_stock_only = True

        return f

    @staticmethod
    def _compact(product: dict) -> dict:
        """Trim a payload to the fields worth sending to the LLM."""
        keys = (
            "id", "title", "brand", "category", "price_inr", "mrp_inr", "rating",
            "num_ratings", "in_stock", "ram_gb", "storage_gb", "processor",
        )
        return {k: product.get(k) for k in keys if product.get(k) is not None}

    @staticmethod
    def _summary(p: dict) -> str:
        avail = "In stock" if p.get("in_stock") else "Out of stock"
        ram = f"{p.get('ram_gb')}GB RAM, " if p.get("ram_gb") else ""
        return (
            f"{p.get('title')} — {ram}₹{p.get('price_inr')}, "
            f"{p.get('rating')}★ ({p.get('num_ratings')}), {avail}"
        )

    # ── Run ────────────────────────────────────────────────────
    async def run(self, ctx: SkillContext) -> SkillResult:
        filters = self._extract_filters(ctx.query)
        payload_filter = filters.to_payload_filter()

        if len(filters.brands) > 1:
            # Comparison across brands: fetch a per-brand quota and merge so every
            # side is represented even if one brand dominates semantically.
            per = max(2, self.top_k // len(filters.brands))
            hits = []
            for brand in filters.brands:
                pf = filters.to_payload_filter()
                pf.any_match.pop("brand", None)
                pf.must_match["brand"] = brand
                hits += await self.store.search(ctx.query, top_k=per, payload_filter=pf)
        else:
            hits = await self.store.search(
                ctx.query, top_k=self.top_k, payload_filter=payload_filter
            )

        products = [self._compact(h.metadata) for h in hits]
        contexts = [self._summary(h.metadata) for h in hits]

        logger.info(
            "product_search.searched",
            request_id=ctx.request_id,
            filters=filters.as_dict(),
            matches=len(products),
        )

        if not products:
            relax = "a higher budget" if filters.max_price else "fewer filters"
            answer = (
                "I couldn't find any products matching that. Try "
                f"{relax} and I'll search again."
            )
            return SkillResult(
                skill=self.name,
                answer=answer,
                contexts=[],
                tools_used=["vector_search", "product_db"],
                metadata={"filters": filters.as_dict(), "match_count": 0},
            )

        answer = await self.llm.chat(
            [
                {"role": "system", "content": PRODUCT_SEARCH_SYSTEM},
                {
                    "role": "user",
                    "content": product_search_user_prompt(
                        ctx.query, filters.as_dict(), products
                    ),
                },
            ]
        )
        return SkillResult(
            skill=self.name,
            answer=answer,
            contexts=contexts,
            tools_used=["vector_search", "product_db"],
            metadata={
                "filters": filters.as_dict(),
                "match_count": len(products),
                "products": products,
            },
        )
