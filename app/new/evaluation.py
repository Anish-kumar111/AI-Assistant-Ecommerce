"""Online evaluation: score every turn with cheap, deterministic signals and aggregate them.

Per-turn signals (no LLM calls):
  grounding         share of answer sentences whose content words mostly appear in the
                    evidence (retrieved chunks / tool output). Low = possible hallucination.
  number_grounding  share of numbers in the answer that appear in the evidence.
  cited             RAG answers should name the source document.
  relevance         cosine(query embedding, answer embedding) - is it on-topic?
  refusal           the assistant said it doesn't know / can't help.
Aggregates (GET /stats): counts per route, cache hit rate, guardrail blocks, rate-limit
rejections, latency p50/p95, time-to-first-token, tokens and cost, mean scores.
Every record also goes to logs/eval.jsonl for offline analysis.

LLM-as-judge faithfulness is offline only (scripts/eval_v1.py --judge): too slow and
costly for the request path.
"""

from __future__ import annotations

import re
import threading
from collections import Counter, defaultdict

import numpy as np

from . import config
from .logging_utils import log_eval

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9.%-]*")
_STOP = set("""a an the and or but if then of to in on at for from by with as is are was were be been
being it its this that these those you your we our us i me my he she they them their can could
will would should may might do does did not no yes so than too very just also about into over
under up down out more most such only own same any all each few other some here there when where
which who whom what why how please hi hello thanks""".split())
_REFUSAL_RE = re.compile(r"\b(i don't have that information|i do not have|not (covered|mentioned) in|"
                         r"i can't help|i cannot help|contact support|isn't available on bazaarly)\b", re.I)


def _content_words(text: str) -> set[str]:
    return {w.strip(".") for w in _WORD_RE.findall(text.lower())} - _STOP


def grounding_score(answer: str, evidence: str, min_overlap: float = 0.6) -> float | None:
    if not evidence or not answer.strip():
        return None
    ev = _content_words(evidence)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(_content_words(s)) >= 3]
    if not sentences:
        return None
    ok = sum(1 for s in sentences
             if len(_content_words(s) & ev) / len(_content_words(s)) >= min_overlap)
    return round(ok / len(sentences), 3)


def number_grounding(answer: str, evidence: str) -> float | None:
    from .guardrails import _numbers  # same number extraction as the output guardrail

    nums = {n for n in _numbers(answer) if n not in {"0", "1"}}
    if not nums or not evidence:
        return None
    return round(len(nums & _numbers(evidence)) / len(nums), 3)


def score_turn(query: str, answer: str, evidence: str, route: str, sources: list[str] | None = None,
               qvec: np.ndarray | None = None, embed_fn=None) -> dict:
    scores: dict = {
        "grounding": grounding_score(answer, evidence),
        "number_grounding": number_grounding(answer, evidence),
        "refusal": bool(_REFUSAL_RE.search(answer)),
    }
    if route == "rag" and sources:
        stems = {s.rsplit(".", 1)[0].replace("_", " ").lower() for s in sources}
        low = answer.lower()
        scores["cited"] = any(s in low or s.replace(" policy", "") in low for s in stems) or "[" in answer
    if qvec is not None and embed_fn is not None and config.EVAL_RELEVANCE and answer.strip():
        try:
            scores["relevance"] = round(float(embed_fn(answer) @ qvec), 3)
        except Exception:  # scoring must never break a request
            pass
    return scores


class Stats:
    """Thread-safe in-process aggregates for /stats."""

    def __init__(self):
        self._lock = threading.Lock()
        self.routes: Counter = Counter()
        self.guardrail_blocks: Counter = Counter()
        self.output_flags: Counter = Counter()
        self.pii_redactions: Counter = Counter()
        self.rate_limited = 0
        self.budget_rejections = 0
        self.errors = 0
        self.llm_calls = 0
        self.tokens = 0
        self.cost_usd = 0.0
        self.latency_ms: list[int] = []
        self.ttft_ms: list[int] = []
        self.score_sums: dict[str, list[float]] = defaultdict(list)

    def record_turn(self, record: dict) -> None:
        with self._lock:
            self.routes[record.get("route", "?")] += 1
            if record.get("blocked"):
                self.guardrail_blocks[record["blocked"]] += 1
            for f in record.get("guard_flags", []):
                self.output_flags[f] += 1
            for p in record.get("pii", []):
                self.pii_redactions[p] += 1
            self.llm_calls += record.get("llm_calls", 0)
            self.tokens += record.get("input_tokens", 0) + record.get("output_tokens", 0)
            self.cost_usd += record.get("cost_usd", 0.0)
            if record.get("total_ms") is not None:
                self.latency_ms = (self.latency_ms + [record["total_ms"]])[-1000:]
            if record.get("ttft_ms") is not None:
                self.ttft_ms = (self.ttft_ms + [record["ttft_ms"]])[-1000:]
            for k, v in (record.get("scores") or {}).items():
                if isinstance(v, int | float):
                    self.score_sums[k] = (self.score_sums[k] + [float(v)])[-1000:]
        log_eval(record)

    def inc(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    @staticmethod
    def _pct(values: list[int], q: float) -> int | None:
        return int(np.percentile(values, q)) if values else None

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "turns": sum(self.routes.values()),
                "routes": dict(self.routes),
                "guardrail_blocks": dict(self.guardrail_blocks),
                "output_flags": dict(self.output_flags),
                "pii_redactions": dict(self.pii_redactions),
                "rate_limited": self.rate_limited,
                "budget_rejections": self.budget_rejections,
                "errors": self.errors,
                "llm_calls": self.llm_calls,
                "tokens": self.tokens,
                "cost_usd": round(self.cost_usd, 6),
                "latency_ms": {"p50": self._pct(self.latency_ms, 50),
                               "p95": self._pct(self.latency_ms, 95)},
                "ttft_ms": {"p50": self._pct(self.ttft_ms, 50), "p95": self._pct(self.ttft_ms, 95)},
                "mean_scores": {k: round(sum(v) / len(v), 3) for k, v in self.score_sums.items() if v},
            }
