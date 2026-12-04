"""Centralized, type-safe configuration.

All settings are read once from the environment (and `.env`) and exposed as a
cached singleton via :func:`get_settings`. Every layer of the system imports
its configuration from here so behaviour is reproducible and auditable.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── App ────────────────────────────────────────────────────
    app_name: str = "ecommerce-support-agent"
    environment: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── LLM provider ───────────────────────────────────────────
    # "openrouter" = hosted model via OpenRouter (default); "local" = Qwen 4-bit on GPU.
    llm_provider: Literal["openrouter", "local"] = "openrouter"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "qwen/qwen3-30b-a3b-instruct-2507"

    # ── Local LLM (only used when LLM_PROVIDER=local) ──────────
    llm_model_name: str = "Qwen/Qwen3-8B"
    llm_cache_dir: str = "D:/AI_Models/HuggingFace"
    llm_load_in_4bit: bool = True
    llm_max_new_tokens: int = 1024
    llm_temperature: float = 0.3
    llm_device_map: str = "auto"

    # ── Embeddings ─────────────────────────────────────────────
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_dir: str = "D:/AI_Models/HuggingFace"

    # ── Vector DB (Qdrant) ─────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "ecommerce_kb"            # policy/FAQ knowledge base (RAG)
    qdrant_products_collection: str = "ecommerce_products"  # product catalog (Product Search)

    # ── SQL skill ──────────────────────────────────────────────
    sql_database_url: str = "sqlite+aiosqlite:///./ecommerce.db"
    sql_read_only: bool = True

    # ── MCP ────────────────────────────────────────────────────
    mcp_config_path: str = "./mcp_servers.json"

    # ── Evaluation ─────────────────────────────────────────────
    eval_enabled: bool = True
    eval_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
