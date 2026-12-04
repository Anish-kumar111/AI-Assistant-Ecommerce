"""E-commerce support assistant v1 - OpenRouter LLM, numpy RAG over policy PDFs, SQLite tools.

Run:   uvicorn app.new.main:app --reload --port 8000

Endpoints
  POST /chat              answer one turn (server-side session)          [rate limited]
  POST /chat/stream       same, Server-Sent Events                       [rate limited]
  POST /v1/chat           adapter for the React frontend (frontend/)     [rate limited]
  GET  /rate-limit        your remaining requests today (does not count)
  GET  /products          catalog search  ?category=&brand=&max_price=&min_ram_gb=&in_stock_only=
  GET  /products/{id}     product details
  GET  /orders/{id}       order status
  GET  /kb/documents      indexed policy documents
  POST /kb/reload         re-index changed documents now and clear the semantic cache
  GET  /stats             online eval + usage aggregates
  GET  /health
  GET  /                  chat UI (React app from frontend/dist, if built)
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db
from .llm import LLMNotConfigured, usage_today
from .logging_utils import log_event
from .pipeline import Assistant, BudgetExceeded
from .ratelimit import DailyRateLimiter, RateInfo, client_key

assistant = Assistant()
limiter: DailyRateLimiter | None = None
_stop_watch = threading.Event()


def _watch_docs():
    """Poll the docs folder; re-index changed files so edits change behaviour without a restart."""
    while not _stop_watch.wait(config.DOCS_WATCH_SECONDS):
        try:
            assistant.sync_docs()
        except Exception as exc:  # keep watching even if one file is broken
            log_event(event="kb_sync_error", error=str(exc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global limiter
    limiter = DailyRateLimiter()
    limiter.prune()
    t0 = time.perf_counter()
    assistant.embed("warm-up")   # load the embedding model now, not on the first user request
    warmup_ms = int((time.perf_counter() - t0) * 1000)
    loaded = assistant.store.load()
    report = assistant.sync_docs()
    log_event(event="startup", index_loaded=loaded, chunks=len(assistant.store.chunks),
              kb_changes=report, embed_warmup_ms=warmup_ms, model=config.SMALL_MODEL_ID, embed=config.EMBED_PROVIDER,
              llm_configured=bool(config.OPENROUTER_API_KEY))
    watcher = None
    if config.DOCS_WATCH_SECONDS > 0:
        _stop_watch.clear()
        watcher = threading.Thread(target=_watch_docs, daemon=True, name="docs-watcher")
        watcher.start()
    yield
    _stop_watch.set()


app = FastAPI(title="E-commerce AI Assistant v1 (OpenRouter)", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                                                  "http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"])


# ── rate limiting ──────────────────────────────────────────────
def _client(request: Request) -> str:
    return client_key(request.headers.get("x-api-key"),
                      request.client.host if request.client else None)


def rate_limit(request: Request) -> RateInfo:
    info = limiter.hit(_client(request))
    if not info.allowed:
        assistant.stats.inc("rate_limited")
        raise HTTPException(status_code=429,
                            detail=f"Daily limit of {info.limit} requests reached. Resets at 00:00 UTC.",
                            headers={**info.headers(), "Retry-After": str(info.reset_seconds)})
    return info


RateLimited = Annotated[RateInfo, Depends(rate_limit)]


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except BudgetExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ── chat ───────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), max_length=64)
    message: str = Field(min_length=1, max_length=1000)


@app.post("/chat")
def chat(req: ChatRequest, response: Response, rl: RateLimited):
    response.headers.update(rl.headers())
    try:
        return _run(assistant.handle, req.message, req.session_id)
    except HTTPException:
        raise
    except Exception as exc:
        assistant.stats.inc("errors")
        log_event(event="error", error=repr(exc))
        raise HTTPException(status_code=502, detail="The assistant is temporarily unavailable.") from exc


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, rl: RateLimited):
    events = assistant.stream(req.message, req.session_id)
    try:
        first = _run(next, events)   # surface budget / config errors as HTTP errors, not mid-stream
    except StopIteration:
        first = None

    def gen():
        if first is not None:
            yield f"data: {json.dumps(first)}\n\n"
        try:
            for ev in events:
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except Exception as exc:
            assistant.stats.inc("errors")
            log_event(event="stream_error", error=repr(exc))
            yield f"data: {json.dumps({'type': 'error', 'detail': 'stream interrupted'})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers=rl.headers())


# Adapter for the existing React UI (frontend/src/api.ts) - same request/response shape.
class V1Message(BaseModel):
    role: str
    content: str


class V1ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    history: list[V1Message] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


@app.post("/v1/chat")
def v1_chat(req: V1ChatRequest, response: Response, rl: RateLimited):
    response.headers.update(rl.headers())
    history = [m.model_dump() for m in req.history if m.role in ("user", "assistant")]
    body = _run(assistant.handle, req.query, history=history, remember=False)
    meta = {k: v for k, v in body.items() if k not in ("answer", "request_id", "route", "total_ms")}
    meta["rate_limit_remaining"] = rl.remaining
    return {"request_id": body["request_id"], "answer": body["answer"], "skill": body["route"],
            "route": {"skill": body["route"], "confidence": 1.0, "reason": "rule-based router",
                      "method": "lexical"},
            "latency_ms": body["total_ms"], "tools_used": body.get("tools_used", []), "metadata": meta}


@app.get("/rate-limit")
def rate_limit_status(request: Request):
    return limiter.peek(_client(request)).__dict__


# ── database fetch API ─────────────────────────────────────────
@app.get("/products")
def list_products(q: str | None = None, category: str | None = None, brand: str | None = None,
                  min_price: float | None = None, max_price: float | None = None,
                  min_ram_gb: int | None = None, in_stock_only: bool = False,
                  sort_by: str = "relevance", limit: int = Query(10, ge=1, le=10)):
    return db.search_products(q, category, brand, min_price, max_price, min_ram_gb,
                              in_stock_only, sort_by, limit)


@app.get("/products/{product_id}")
def product(product_id: str):
    try:
        return db.get_product(product_id)
    except db.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/orders/{order_id}")
def order(order_id: str):
    try:
        return db.get_order(order_id)
    except db.NotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# ── knowledge base / ops ───────────────────────────────────────
@app.get("/kb/documents")
def kb_documents():
    return {"version": assistant.store.version, "documents": assistant.store.documents()}


@app.post("/kb/reload")
def kb_reload():
    return assistant.sync_docs()


@app.get("/stats")
def stats():
    return {**assistant.stats.snapshot(), "cache": assistant.cache.stats(), "llm_usage_today": usage_today()}


@app.get("/health")
def health():
    return {"status": "ok", "environment": "v1", "llm_loaded": bool(config.OPENROUTER_API_KEY),
            "vector_backend": "numpy", "model": config.SMALL_MODEL_ID,
            "chunks": len(assistant.store.chunks), "kb_version": assistant.store.version}


# ── chat UI (frontend/dist, built into the Docker image) ───────
# Mounted last so every API route above takes precedence; "/" serves the React app.
if os.path.isdir(config.FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="ui")
