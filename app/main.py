"""FastAPI application entrypoint.

Startup order matters and mirrors the architecture diagram:
  logging -> embedder -> vector store -> local LLM -> MCP servers -> orchestrator.

The local LLM and embedder are loaded **once** here (not per request). Set
``ESA_SKIP_MODEL_LOAD=1`` to boot the API without loading heavy models (useful
for smoke tests / CI / docs generation).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings
from app.llm import get_llm
from app.mcp import get_mcp_manager
from app.observability.logging import configure_logging, get_logger
from app.orchestrator import get_orchestrator
from app.vectordb import get_embedder, get_vector_store

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("app.starting", env=settings.environment, name=settings.app_name)

    skip_models = os.getenv("ESA_SKIP_MODEL_LOAD") == "1"

    if not skip_models:
        # Embedder + vector store first so RAG is ready.
        get_embedder().load()
        await get_vector_store().ensure_collection()
        # Then the heavy 4-bit LLM.
        get_llm().load()
    else:
        logger.warning("app.skip_model_load")

    # Connect MCP servers (no-op if none enabled).
    mcp = get_mcp_manager()
    await mcp.connect()

    # Build the orchestrator (wires routing + skills + evaluation).
    get_orchestrator()
    logger.info("app.ready")

    try:
        yield
    finally:
        await mcp.aclose()
        logger.info("app.stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Ecommerce Support Agent",
        version="0.1.0",
        description="Skill-orchestrated support agent: local LLM + RAG + SQL + MCP.",
        lifespan=lifespan,
    )
    app.include_router(router)

    # Allow the React dev server (and other local front-ends) to call the API.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", tags=["ops"])
    async def root() -> dict[str, str]:
        return {"service": settings.app_name, "docs": "/docs"}

    return app


app = create_app()
