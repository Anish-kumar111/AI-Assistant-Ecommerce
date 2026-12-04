"""Settings for the v1 assistant (OpenRouter + numpy RAG + SQLite).

Values come from the environment / ``.env`` and are read as ``config.NAME``
(module ``__getattr__`` delegates to the settings object), e.g. ``config.TOP_K``.
Tests override with ``config.settings.TOP_K = 2``. Always read config at call
time (not in default arguments) so overrides take effect.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                                      extra="ignore", case_sensitive=False)

    # ── OpenRouter (OpenAI-compatible API) ─────────────────────
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    APP_NAME: str = "ecommerce-support-agent"
    # Qwen via OpenRouter keeps behaviour close to the old local Qwen, and supports tools.
    SMALL_MODEL_ID: str = "qwen/qwen3-30b-a3b-instruct-2507"
    JUDGE_MODEL_ID: str = "qwen/qwen3-30b-a3b-instruct-2507"
    MAX_OUTPUT_TOKENS: int = 600
    TEMPERATURE: float = 0.2

    # Fallback price table (USD per 1M tokens: input, output) used only if OpenRouter
    # doesn't return usage.cost in the response.
    PRICES: dict[str, tuple[float, float]] = {
        "qwen/qwen3-30b-a3b-instruct-2507": (0.10, 0.30),
        "qwen/qwen3-32b": (0.08, 0.28),
        "openai/gpt-4o-mini": (0.15, 0.60),
        "openai/gpt-4.1-mini": (0.40, 1.60),
    }

    # ── Embeddings ─────────────────────────────────────────────
    # "local": sentence-transformers on CPU/GPU (free, offline).
    # "openrouter": hosted embedding model (no torch needed at runtime).
    EMBED_PROVIDER: str = "local"
    LOCAL_EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_CACHE_DIR: str = "D:/AI_Models/HuggingFace"
    OPENROUTER_EMBED_MODEL: str = "openai/text-embedding-3-small"

    # ── RAG ────────────────────────────────────────────────────
    DOCS_DIR: str = "data/docs"
    INDEX_DIR: str = "data/index"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    TOP_K: int = 4
    # Below this cosine score nothing is "relevant" -> answer "I don't know" with no LLM call.
    # all-MiniLM-L6-v2 scores run lower than large hosted models; tune with scripts/eval_v1.py.
    MIN_RETRIEVAL_SCORE: float = 0.30
    DOCS_WATCH_SECONDS: int = 10          # poll data/docs for changes; 0 disables

    # ── Semantic cache ─────────────────────────────────────────
    CACHE_THRESHOLD: float = 0.92
    CACHE_TTL_SECONDS: int = 3600
    CACHE_MAX_SIZE: int = 500

    # ── Agent / conversation ───────────────────────────────────
    MAX_TOOL_STEPS: int = 4
    MAX_HISTORY_MESSAGES: int = 8         # last N messages (4 user/assistant pairs)

    # ── Limits ─────────────────────────────────────────────────
    DAILY_TOKEN_CAP: int = 300_000        # whole service, all clients
    RATE_LIMIT_PER_DAY: int = 100         # requests per client per UTC day
    RUNTIME_DB: str = "data/runtime/usage.db"

    # ── Data ───────────────────────────────────────────────────
    SHOP_DB: str = "data/shop.db"
    FRONTEND_DIR: str = "frontend/dist"   # built React UI served at "/" (npm run build)

    # ── Evaluation / guardrails ────────────────────────────────
    EVAL_LOG_PATH: str = "logs/eval.jsonl"
    EVENT_LOG_PATH: str = "logs/events.jsonl"
    EVAL_RELEVANCE: bool = True           # embed the answer to score query-answer relevance
    LOG_MAX_MB: int = 20                  # rotate logs/*.jsonl beyond this size


settings = Settings()


def __getattr__(name: str):
    try:
        return getattr(settings, name)
    except AttributeError:
        raise AttributeError(f"config has no setting {name!r}") from None
