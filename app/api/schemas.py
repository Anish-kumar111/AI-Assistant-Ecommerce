"""Request/response models for the public API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str = Field(..., examples=["user", "assistant"])
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["Where is my order #1024?"])
    history: list[ChatMessage] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouteInfo(BaseModel):
    skill: str
    confidence: float
    reason: str
    method: str


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    skill: str
    route: RouteInfo
    latency_ms: float
    tools_used: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Add documents to the knowledge base used by the RAG skill."""

    documents: list[str] = Field(..., min_length=1)
    metadatas: list[dict[str, Any]] | None = None


class IngestResponse(BaseModel):
    ingested: int
    ids: list[str]


class HealthResponse(BaseModel):
    status: str
    environment: str
    llm_loaded: bool
    vector_backend: str
