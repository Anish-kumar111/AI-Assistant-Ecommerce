"""OpenRouter chat wrapper with token / cost / latency accounting and a daily token cap.

OpenRouter speaks the OpenAI Chat Completions protocol, so we use the ``openai`` SDK
with ``base_url=https://openrouter.ai/api/v1``. Messages are OpenAI-style dicts:
``{"role": "user"|"assistant"|"tool", "content": str, ...}``.

Cost: we ask OpenRouter to include ``usage.cost`` (real USD charged). If a provider
doesn't return it, we fall back to the PRICES table in config.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import UTC, datetime

from . import config

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LLMNotConfigured(RuntimeError):
    """Raised when OPENROUTER_API_KEY is missing."""


_client = None
_client_lock = threading.Lock()


def get_client():
    """Lazily build the OpenAI client pointed at OpenRouter (no key needed until first call)."""
    global _client
    with _client_lock:
        if _client is None:
            if not config.OPENROUTER_API_KEY:
                raise LLMNotConfigured("OPENROUTER_API_KEY is not set. Add it to .env.")
            from openai import OpenAI

            _client = OpenAI(
                base_url=config.OPENROUTER_BASE_URL,
                api_key=config.OPENROUTER_API_KEY,
                timeout=60,
                max_retries=2,
                default_headers={"X-Title": config.APP_NAME},
            )
    return _client


# ── Daily token budget (whole service) ─────────────────────────
_usage = {"day": None, "tokens": 0, "cost_usd": 0.0, "calls": 0}
_usage_lock = threading.Lock()


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _track(tokens: int, cost: float) -> None:
    with _usage_lock:
        if _usage["day"] != _today():
            _usage.update(day=_today(), tokens=0, cost_usd=0.0, calls=0)
        _usage["tokens"] += tokens
        _usage["cost_usd"] += cost
        _usage["calls"] += 1


def budget_exceeded() -> bool:
    with _usage_lock:
        return _usage["day"] == _today() and _usage["tokens"] >= config.DAILY_TOKEN_CAP


def usage_today() -> dict:
    with _usage_lock:
        if _usage["day"] != _today():
            return {"day": _today(), "tokens": 0, "cost_usd": 0.0, "calls": 0,
                    "token_cap": config.DAILY_TOKEN_CAP}
        return {**_usage, "cost_usd": round(_usage["cost_usd"], 6),
                "token_cap": config.DAILY_TOKEN_CAP}


def estimate_cost(model_id: str, in_tok: int, out_tok: int) -> float:
    pin, pout = config.PRICES.get(model_id, (0.0, 0.0))
    return round((in_tok * pin + out_tok * pout) / 1_000_000, 6)


def _usage_numbers(usage, model_id: str) -> tuple[int, int, float]:
    if usage is None:
        return 0, 0, 0.0
    in_tok = getattr(usage, "prompt_tokens", 0) or 0
    out_tok = getattr(usage, "completion_tokens", 0) or 0
    cost = getattr(usage, "cost", None)  # OpenRouter extension field
    if cost is None:
        cost = estimate_cost(model_id, in_tok, out_tok)
    return in_tok, out_tok, round(float(cost), 6)


def _clean(text: str | None) -> str:
    return _THINK_RE.sub("", text or "").strip()


# ── Calls ──────────────────────────────────────────────────────
def converse(messages: list[dict], system: str, model_id: str | None = None,
             tools: list[dict] | None = None, max_tokens: int | None = None,
             temperature: float | None = None) -> dict:
    """One chat completion. Returns text, tool calls, usage, cost and latency."""
    model_id = model_id or config.SMALL_MODEL_ID
    kwargs = dict(
        model=model_id,
        messages=[{"role": "system", "content": system}, *messages],
        max_tokens=max_tokens or config.MAX_OUTPUT_TOKENS,
        temperature=config.TEMPERATURE if temperature is None else temperature,
        extra_body={"usage": {"include": True}},
    )
    if tools:
        kwargs["tools"] = tools

    t0 = time.perf_counter()
    resp = get_client().chat.completions.create(**kwargs)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    in_tok, out_tok, cost = _usage_numbers(resp.usage, model_id)
    _track(in_tok + out_tok, cost)

    choice = resp.choices[0]
    msg = choice.message
    tool_calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_invalid_json": tc.function.arguments}
        tool_calls.append({"id": tc.id, "name": tc.function.name, "input": args})

    # Assistant message in the exact shape the API expects back on the next turn.
    message: dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        message["tool_calls"] = [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
            for tc in msg.tool_calls
        ]
    return {
        "message": message,
        "text": _clean(msg.content),
        "tool_calls": tool_calls,
        "stop_reason": "tool_use" if tool_calls else choice.finish_reason,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": cost,
        "latency_ms": latency_ms,
        "model_id": model_id,
    }


def converse_stream(messages: list[dict], system: str, model_id: str | None = None,
                    max_tokens: int | None = None, temperature: float | None = None):
    """Yields ("text", delta) events as they arrive, then one final ("usage", {...})."""
    model_id = model_id or config.SMALL_MODEL_ID
    stream = get_client().chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": system}, *messages],
        max_tokens=max_tokens or config.MAX_OUTPUT_TOKENS,
        temperature=config.TEMPERATURE if temperature is None else temperature,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"usage": {"include": True}},
    )
    usage = None
    in_think = False
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta.content or ""
            # Drop <think>...</think> blocks from reasoning models while streaming.
            if "<think>" in delta:
                in_think = True
            if in_think:
                if "</think>" in delta:
                    in_think = False
                    delta = delta.split("</think>", 1)[1]
                else:
                    continue
            if delta:
                yield "text", delta
        if getattr(chunk, "usage", None):
            usage = chunk.usage   # arrives in the last chunk
    in_tok, out_tok, cost = _usage_numbers(usage, model_id)
    _track(in_tok + out_tok, cost)
    yield "usage", {"input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": cost,
                    "model_id": model_id}
