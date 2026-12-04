"""Bounded tool-use loop for order and product questions.

Loop: call the model with tool schemas -> if it asks for tools, run them, append the
assistant tool-call message + one ``tool`` message per call -> repeat, at most
MAX_TOOL_STEPS model calls. Tokens and cost are accumulated across all steps.

Two cost / accuracy tricks:
  * Prefetch: if the router already extracted an order ID, we fetch the order before
    the first model call and put it in the prompt, so most order questions need ONE
    model call instead of two (tool request + final answer).
  * Policy grounding: retrieved policy chunks are added to the system prompt, so
    "can I return ORD-1024?" is answered from the *current* refund policy PDF plus
    live order facts. Edit the PDF and the answer changes.
"""

from __future__ import annotations

import json

from . import config, db
from .llm import converse

TOOLS = [
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up a customer order by ID: status, item, dates, days since delivery, "
                       "payment method, carrier and tracking.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "Order ID, e.g. ORD-1024"}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the product catalog with optional filters. Returns up to `limit` "
                       "products with price, MRP, rating and stock.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Keywords, e.g. 'ryzen 7' or 'macbook'"},
            "category": {"type": "string", "enum": list(db.CATEGORIES)},
            "brand": {"type": "string"},
            "min_price": {"type": "number", "description": "Rupees"},
            "max_price": {"type": "number", "description": "Rupees"},
            "min_ram_gb": {"type": "integer"},
            "in_stock_only": {"type": "boolean"},
            "sort_by": {"type": "string", "enum": list(db.SORTS)},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10}}}}},
    {"type": "function", "function": {
        "name": "get_product_details",
        "description": "Full details for one product ID (e.g. LAP-002): specs, warranty, "
                       "returnability, GST rate, HSN, seller, country of origin, stock.",
        "parameters": {"type": "object", "properties": {
            "product_id": {"type": "string"}}, "required": ["product_id"]}}},
]

SYSTEM = """You are the Bazaarly customer-support assistant for an Indian online marketplace.
Rules:
- Use tools for order and product data; never guess prices, stock, dates or order details.
- If the customer asks about their order but gives no order ID, ask for it (format ORD-1234).
- Apply the POLICY EXCERPTS below when the question involves returns, refunds, cancellation,
  warranty, GST or restricted items. Base eligibility on the order facts (category, status,
  days_since_delivery, returnable) and quote the rule you applied. If the excerpts don't cover
  it, say so and suggest contacting support.
- You cannot make changes (no refunds, cancellations or returns). Tell the customer how to do it
  themselves (My Orders).
- Prices are in Indian rupees; write them like Rs. 56,490. Be brief and friendly."""

_MAX_TOOL_RESULT_CHARS = 4000


def _execute(name: str, args: dict) -> dict:
    """Run one tool with validated arguments. Errors are returned to the model, not raised."""
    try:
        if "_invalid_json" in args:
            return {"error": "arguments were not valid JSON"}
        if name == "get_order_status":
            return db.get_order(str(args.get("order_id", "")))
        if name == "get_product_details":
            return db.get_product(str(args.get("product_id", "")))
        if name == "search_products":
            allowed = {"query", "category", "brand", "min_price", "max_price", "min_ram_gb",
                       "in_stock_only", "sort_by", "limit"}
            results = db.search_products(**{k: v for k, v in args.items() if k in allowed})
            return {"count": len(results), "products": results}
        return {"error": f"unknown tool {name}"}
    except (db.NotFound, ValueError, TypeError) as exc:
        return {"error": str(exc)}


def build_system(policy_context: str, prefetched: dict | None) -> str:
    parts = [SYSTEM]
    if policy_context:
        parts.append(f"POLICY EXCERPTS:\n{policy_context}")
    if prefetched:
        parts.append(f"ORDER DATA (already looked up):\n{json.dumps(prefetched)}")
    return "\n\n".join(parts)


def run_tool_agent(history: list[dict], user_message: str, policy_context: str = "",
                   order_id: str | None = None) -> dict:
    messages = history + [{"role": "user", "content": user_message}]
    totals = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "llm_calls": 0}
    tools_used: list[str] = []
    evidence: list[str] = [policy_context] if policy_context else []

    prefetched = None
    if order_id:
        prefetched = _execute("get_order_status", {"order_id": order_id})
        tools_used.append("get_order_status(prefetch)")
        evidence.append(json.dumps(prefetched))
    system = build_system(policy_context, prefetched)

    for _ in range(config.MAX_TOOL_STEPS):
        r = converse(messages, system, tools=TOOLS)
        for k in ("input_tokens", "output_tokens", "cost_usd"):
            totals[k] += r[k]
        totals["llm_calls"] += 1

        if r["stop_reason"] != "tool_use":
            return {"answer": r["text"], "tools_used": tools_used,
                    "evidence": "\n".join(evidence), **totals}

        messages.append(r["message"])
        for tc in r["tool_calls"]:
            result = _execute(tc["name"], tc["input"])
            tools_used.append(tc["name"])
            payload = json.dumps(result, default=str)[:_MAX_TOOL_RESULT_CHARS]
            evidence.append(payload)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": payload})

    return {"answer": "Sorry, I couldn't complete that lookup. Please try again.",
            "tools_used": tools_used, "evidence": "\n".join(evidence), "step_limit_hit": True,
            **totals}
