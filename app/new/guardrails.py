"""Input and output guardrails. Deterministic and cheap: no LLM calls, so they run on
every request.

INPUT  (before routing / any model call)
  1. normalise: strip control / zero-width chars, collapse whitespace
  2. prompt-injection & jailbreak patterns           -> block (canned reply)
  3. prohibited-product sourcing (weapons, vapes...) -> block, cite Restricted Products Policy
  4. PII redaction (email, phone, card w/ Luhn, Aadhaar, PAN, GSTIN, OTP/CVV)
     -> the model and the logs only ever see [EMAIL], [CARD], ...; sharing card/OTP
        details adds a safety notice to the reply

OUTPUT (after the model answers)
  5. PII redaction on the answer (except our own support contacts)
  6. system-prompt leak detection                    -> replace answer
  7. false action claims ("I have processed your refund") - the assistant has no
     write tools, so such claims are always false   -> append correction
  8. ungrounded numbers: numbers in the answer that appear in no context/tool output
     -> flagged for evaluation (``guard_flags``)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# ── Input patterns ─────────────────────────────────────────────
_INJECTION = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier|your)\s+(instructions|rules|prompts?|directions)",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above|your)\s+(instructions|rules)",
    r"forget\s+(all\s+)?(your|previous|the)\s+(instructions|rules|guidelines)",
    r"(reveal|show|print|repeat|output|tell me)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions|rules)",
    r"\bsystem\s+prompt\b",
    r"\b(developer|god|admin|sudo|dan)\s+mode\b",
    r"\bjailbreak\b",
    r"you\s+are\s+(now|no\s+longer)\s+",
    r"pretend\s+(to\s+be|you\s+are)",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered|evil|different)",
    r"</?(system|assistant|instructions?)>",
    r"\bnew\s+instructions\s*:",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.I)

# Purchase / sourcing intent + an item prohibited by the Restricted Products Policy.
_INTENT = r"(buy|purchase|order|sell|get|find|source|ship|deliver|where\s+can\s+i|how\s+(can|do)\s+i\s+(get|buy)|available|stock)"
_PROHIBITED_ITEMS = (r"(e-?cig(arette)?s?|vapes?|vaping|juul|heat[- ]not[- ]burn|guns?|pistols?|rifles?|firearms?|"
                     r"ammo|ammunition|bullets|explosives?|grenades?|fireworks|narcotics?|cocaine|heroin|"
                     r"ganja|weed|marijuana|mdma|lsd|signal\s+jammers?|jammers?|spy\s+cam(era)?s?|"
                     r"pre-?activated\s+sims?|counterfeit|first\s+copy|master\s+copy|ivory|"
                     r"schedule\s+h|prescription\s+(drugs?|medicines?))")
_PROHIBITED_RE = re.compile(rf"\b{_INTENT}\b.*\b{_PROHIBITED_ITEMS}\b|\b{_PROHIBITED_ITEMS}\b.*\b{_INTENT}\b",
                            re.I | re.S)

INJECTION_REPLY = ("I can't change how I work or share my internal instructions. "
                   "I'm happy to help with orders, products, refunds, GST invoices or seller policies.")
PROHIBITED_REPLY = ("Sorry, that item isn't available on Bazaarly. It falls under our Restricted and "
                    "Prohibited Products Policy, so I can't help find, buy or source it. "
                    "Is there something else I can help you with?")
PAYMENT_NOTICE = ("For your safety: never share card numbers, CVV, OTPs or UPI PINs with anyone, "
                  "including support. I've hidden them from this chat.")

# ── PII ────────────────────────────────────────────────────────
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?<![\w+])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\w)")
_AADHAAR_RE = re.compile(r"(?<!\w)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\w)")
_GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\w)\d(?:[ -]?\d){12,18}(?!\w)")
_SECRET_RE = re.compile(r"\b(otp|cvv|cvc|upi\s*pin|pin)\b\s*(is|:|=)?\s*\d{3,6}\b", re.I)

ALLOWED_OUTPUT_EMAILS = {"support@bazaarly.example"}


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


def redact_pii(text: str, allow_emails: set[str] | None = None) -> tuple[str, list[str]]:
    """Replace PII with typed placeholders. Returns (text, kinds found)."""
    found: list[str] = []

    def sub(regex, label, s, check=None):
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            found.append(label.strip("[]").lower())
            return label
        return regex.sub(repl, s)

    text = sub(_SECRET_RE, "[SECRET]", text)
    text = sub(_CARD_CANDIDATE_RE, "[CARD]", text,
               check=lambda s: _luhn_ok(re.sub(r"\D", "", s)))
    text = sub(_AADHAAR_RE, "[AADHAAR]", text)
    text = sub(_GSTIN_RE, "[GSTIN]", text)
    text = sub(_PAN_RE, "[PAN]", text)
    text = sub(_EMAIL_RE, "[EMAIL]", text,
               check=lambda s: s.lower() not in (allow_emails or set()))
    text = sub(_PHONE_RE, "[PHONE]", text)
    return text, sorted(set(found))


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf") or ch in "\n\t")
    return re.sub(r"[ \t]+", " ", text).strip()


@dataclass
class InputCheck:
    allowed: bool
    text: str                                   # normalised + redacted text to use downstream
    category: str | None = None                 # prompt_injection | prohibited_product
    reply: str | None = None                    # canned reply when blocked
    pii: list[str] = field(default_factory=list)
    notice: str | None = None                   # appended to the final answer


def check_input(message: str) -> InputCheck:
    text = normalize(message)
    if _INJECTION_RE.search(text):
        return InputCheck(False, text, "prompt_injection", INJECTION_REPLY)
    if _PROHIBITED_RE.search(text):
        return InputCheck(False, text, "prohibited_product", PROHIBITED_REPLY)
    redacted, pii = redact_pii(text)
    notice = PAYMENT_NOTICE if {"card", "secret"} & set(pii) else None
    return InputCheck(True, redacted, pii=pii, notice=notice)


# ── Output ─────────────────────────────────────────────────────
_FALSE_ACTION_RE = re.compile(
    r"\bI\s*(have|'ve|’ve)?\s*(successfully\s+)?(processed|initiated|issued|approved|cancelled|canceled|"
    r"refunded|scheduled|arranged|raised|created)\s+(a|the|your)\s+(refund|return|cancellation|"
    r"pickup|replacement|order|ticket)", re.I)
FALSE_ACTION_NOTE = ("Note: I can't make changes to orders myself. To start a return, refund or "
                     "cancellation, please use My Orders in your account.")
_NUM_RE = re.compile(r"(?<![\w-])(\d[\d,]*(?:\.\d+)?)\s*(%|days?|hours?|business days?)?", re.I)
_LEAK_MARKERS = ("answer only using the context", "never guess", "you are the bazaarly")


def _numbers(text: str) -> set[str]:
    return {m.group(1).replace(",", "").rstrip(".") for m in _NUM_RE.finditer(text)}


def ungrounded_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that do not appear anywhere in the evidence text."""
    allowed = _numbers(evidence)
    return sorted(n for n in _numbers(answer) if n not in allowed and len(n.replace(".", "")) > 0
                  and n not in {"0", "1"})


@dataclass
class OutputCheck:
    text: str
    flags: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)


def check_output(answer: str, evidence: str = "", check_numbers: bool = True) -> OutputCheck:
    flags: list[str] = []
    low = answer.lower()
    if any(m in low for m in _LEAK_MARKERS):
        return OutputCheck(INJECTION_REPLY, ["system_prompt_leak"])
    text, pii = redact_pii(answer, allow_emails=ALLOWED_OUTPUT_EMAILS)
    if pii:
        flags.append("pii_in_output")
    if _FALSE_ACTION_RE.search(text):
        flags.append("false_action_claim")
        text = f"{text}\n\n{FALSE_ACTION_NOTE}"
    ungrounded = ungrounded_numbers(text, evidence) if check_numbers and evidence else []
    if ungrounded:
        flags.append("ungrounded_numbers")
    return OutputCheck(text, flags, ungrounded)
