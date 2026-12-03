"""Golden datasets shared across the deepeval suites.

Each golden encodes the *expected* behaviour of one support turn:
  * which skill should be routed to (tool-usage),
  * the grounding context the answer must stay faithful to (faithfulness),
  * a latency budget (latency).

Keep this curated and reviewed — it is the contract production is measured against.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Golden:
    query: str
    expected_skill: str                      # rag | sql | coding
    expected_tools: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)
    latency_budget_s: float = 8.0


GOLDENS: list[Golden] = [
    Golden(
        query="Show me laptops under ₹60,000 with 16GB RAM",
        expected_skill="product_search",
        expected_tools=["vector_search", "product_db"],
        latency_budget_s=10.0,
    ),
    Golden(
        query="Recommend a smartphone under 30000",
        expected_skill="product_search",
        expected_tools=["vector_search", "product_db"],
        latency_budget_s=10.0,
    ),
    Golden(
        query="What is your return policy for opened electronics?",
        expected_skill="rag",
        context=[
            "Electronics may be returned within 30 days of delivery. Opened "
            "electronics are accepted if all original accessories are included; "
            "a 15% restocking fee applies to opened items."
        ],
        latency_budget_s=8.0,
    ),
    Golden(
        query="How long does standard shipping take?",
        expected_skill="rag",
        context=[
            "Standard shipping is delivered within 5-7 business days. Express "
            "shipping arrives in 2 business days."
        ],
    ),
    Golden(
        query="Where is my order #1024?",
        expected_skill="sql",
        expected_tools=["sql.execute"],
        latency_budget_s=10.0,
    ),
    Golden(
        query="How many units of the HP Pavilion 15 are in stock?",
        expected_skill="sql",
        expected_tools=["sql.execute"],
    ),
    Golden(
        query="Write a Python function to validate an email address with regex.",
        expected_skill="coding",
        latency_budget_s=12.0,
    ),
]
