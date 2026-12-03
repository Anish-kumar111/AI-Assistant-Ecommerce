"""API routes.

Endpoints:
  POST /v1/chat     — main entry: route + answer a support turn
  POST /v1/ingest   — add documents to the RAG knowledge base
  GET  /health      — liveness/readiness probe
  GET  /metrics     — Prometheus exposition
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)
from app.config import get_settings
from app.llm import get_llm
from app.observability.logging import bind_request_context, get_logger
from app.observability.metrics import REGISTRY, track_request
from app.orchestrator import get_orchestrator
from app.skills.base import SkillContext
from app.vectordb import get_vector_store

logger = get_logger(__name__)
router = APIRouter()


@router.post("/v1/chat", response_model=ChatResponse, tags=["chat"])
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    bind_request_context(request_id=request_id)

    with track_request("/v1/chat"):
        ctx = SkillContext(
            query=req.query,
            request_id=request_id,
            history=[m.model_dump() for m in req.history],
            metadata=req.metadata,
        )
        resp = await get_orchestrator().handle(ctx)

    return ChatResponse(
        request_id=resp.request_id,
        answer=resp.answer,
        skill=resp.skill,
        route=resp.route,
        latency_ms=resp.latency_ms,
        tools_used=resp.tools_used,
        metadata=resp.metadata,
    )


@router.post("/v1/ingest", response_model=IngestResponse, tags=["knowledge-base"])
async def ingest(req: IngestRequest) -> IngestResponse:
    with track_request("/v1/ingest"):
        store = get_vector_store()
        await store.ensure_collection()
        ids = await store.upsert(req.documents, req.metadatas)
    return IngestResponse(ingested=len(ids), ids=ids)


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    s = get_settings()
    return HealthResponse(
        status="ok",
        environment=s.environment,
        llm_loaded=get_llm().is_loaded,
        vector_backend="qdrant",
    )


@router.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
