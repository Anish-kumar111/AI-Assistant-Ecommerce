"""Rule-based routing: cheap regex classification before any model is involved.

Routes
  greeting -> canned reply, zero LLM calls
  order    -> tool agent (order lookup) + policy context
  product  -> tool agent (catalog search / product details) + policy context
  rag      -> retrieval-augmented answer from the policy documents (default)

Order matters: an order ID beats everything; "my order" without an ID goes to the
agent (to ask for the ID) unless it is really a policy question; policy words beat product words
("can I return a laptop?" is a policy question, "is the HP laptop in stock?" is not).
"""

from __future__ import annotations

import re

GREETING_REPLY = ("Hi! I'm the Bazaarly support assistant. I can track an order "
                  "(e.g. ORD-1024), find products and check stock, or answer questions "
                  "about refunds, GST invoices, listing rules and restricted products.")
THANKS_REPLY = "You're welcome! Anything else I can help with?"

_GREETING = re.compile(
    r"^\s*(hi+|hello|hey+|hiya|namaste|good\s+(morning|afternoon|evening)|yo)"
    r"(\s+(there|team|bazaarly))?\s*[!.?]*\s*$", re.I)
_THANKS = re.compile(r"^\s*(thanks|thank\s+you|thx|ty|ok(ay)?|cool|great|bye|goodbye)"
                     r"(\s+(a lot|so much|again))?\s*[!.]*\s*$", re.I)

ORDER_ID_RE = re.compile(r"\b(?:ORD[-\s]?(\d{3,6}))\b|(?:order\s*(?:id|no\.?|number)?\s*#?\s*(\d{4,6})\b)"
                         r"|#(\d{4,6})\b", re.I)
_MY_ORDER = re.compile(r"\b(where\s+is|track|status\s+of|cancel|return|refund\s+for)\s+my\s+"
                       r"(order|package|parcel|delivery)\b|\bmy\s+(order|package|parcel)\b", re.I)
_POLICY = re.compile(
    r"\b(polic(y|ies)|return|refund|replace(ment)?|cancel|exchange|restocking|warranty|"
    r"gst|gstin|tcs|hsn|invoice|tax|input tax credit|itc|seller|listing|list my|mrp|bis|"
    r"restricted|prohibited|banned|allowed to (sell|buy)|legal|cod refund|emi|damaged|defective|"
    r"broken|wrong item|missing item)\b", re.I)
_PRODUCT = re.compile(
    r"\b([A-Z]{3}-\d{3})\b|\b(in\s+stock|stock|available|availability|price|cost|how\s+much|"
    r"specs?|specifications?|compare|recommend|suggest|show\s+me|cheapest|budget|best|"
    r"under\s+(rs\.?|₹)?\s*\d|laptops?|phones?|smartphones?|mobiles?|headphones?|earbuds|"
    r"earphones|power\s*banks?|chargers?|tablets?|smart\s*watch(es)?|macbook|iphone)\b", re.I)


def extract_order_id(text: str) -> str | None:
    m = ORDER_ID_RE.search(text)
    if not m:
        return None
    digits = next(g for g in m.groups() if g)
    return f"ORD-{digits}"


def classify(message: str) -> str:
    if _GREETING.match(message):
        return "greeting"
    if _THANKS.match(message):
        return "thanks"
    if extract_order_id(message):
        return "order"
    policy = _POLICY.search(message)
    if _MY_ORDER.search(message) and not policy:
        return "order"          # "where is my order?" -> agent asks for the ID
    if policy:
        return "rag"            # "my parcel arrived damaged..." -> answer from policy, no ID needed
    if _PRODUCT.search(message):
        return "product"
    return "rag"
