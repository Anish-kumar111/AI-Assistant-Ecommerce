"""Fixtures for the v1 assistant: fake embedder + fake LLM, temp dirs. No network, no GPU."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from app.new import config

DIM = 256


def fake_embed_many(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words hashing embedder (unit vectors)."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(out[i])
        out[i] = out[i] / n if n else out[i]
    return out


def fake_embed(text: str) -> np.ndarray:
    return fake_embed_many([text])[0]


REFUND_MD = """# Test Refund Policy

## 1. Refund timelines

UPI refunds take {upi} business days after the return passes quality check.

Card refunds take 5 to 7 business days.

## 2. Return windows

Laptops can be returned within 7 days of delivery for defects only.
"""


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "refund_policy.md").write_text(REFUND_MD.format(upi="1 to 3"), encoding="utf-8")
    s = config.settings
    for name, val in {"DOCS_DIR": str(docs), "INDEX_DIR": str(tmp_path / "index"),
                      "RUNTIME_DB": str(tmp_path / "usage.db"), "EVAL_LOG_PATH": str(tmp_path / "eval.jsonl"),
                      "EVENT_LOG_PATH": str(tmp_path / "events.jsonl"), "DOCS_WATCH_SECONDS": 0,
                      "MIN_RETRIEVAL_SCORE": 0.2, "OPENROUTER_API_KEY": "test-key"}.items():
        monkeypatch.setattr(s, name, val)
    return tmp_path


class FakeConverse:
    """Stands in for llm.converse. Echoes the CONTEXT it was given so tests can see grounding."""

    def __init__(self, script: list[dict] | None = None):
        self.calls: list[dict] = []
        self.script = list(script or [])

    def __call__(self, messages, system, model_id=None, tools=None, **kw):
        self.calls.append({"messages": messages, "system": system, "tools": tools})
        base = {"input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0001, "latency_ms": 5,
                "model_id": "fake", "tool_calls": [], "stop_reason": "stop"}
        if self.script:
            step = self.script.pop(0)
            if "tool_calls" in step:
                return {**base, "text": "", "stop_reason": "tool_use", "tool_calls": step["tool_calls"],
                        "message": {"role": "assistant", "content": "", "tool_calls": [
                            {"id": tc["id"], "type": "function",
                             "function": {"name": tc["name"], "arguments": "{}"}}
                            for tc in step["tool_calls"]]}}
            return {**base, "text": step["text"], "message": {"role": "assistant", "content": step["text"]}}
        last = messages[-1]["content"]
        m = re.search(r"UPI refunds take ([\w ]+?) business days", last)
        text = (f"UPI refunds take {m.group(1)} business days [refund_policy.md]." if m
                else "Here is what I found.")
        return {**base, "text": text, "message": {"role": "assistant", "content": text}}
