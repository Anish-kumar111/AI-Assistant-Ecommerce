# Ecommerce Support Agent

An enterprise, **fully-local** ecommerce customer-support agent. A FastAPI
service routes each user turn through a **Skill Orchestrator** to one of its
skills — **Product Search**, **RAG**, **SQL**, **Coding** — each backed by a
locally-hosted, 4-bit quantized LLM (Qwen3-8B), MCP tool servers, and a vector
database. Every turn is scored by an evaluation layer and surfaced as logs +
Prometheus metrics, with a `deepeval` suite gating quality in CI.

## Architecture

```
                 User
                   │
                   ▼
            API (FastAPI)            app/api  +  app/main.py
                   │
                   ▼
         Skill Orchestrator          app/orchestrator
                   │
     ┌─────────────┼──────────────┐
     ▼             ▼              ▼
  Skill A       Skill B        Skill C
 (Coding)       (RAG)          (SQL)         app/skills
     │             │              │
     ├──────┬──────┴──────┬───────┤
     ▼      ▼             ▼
 Local LLM  MCP Servers  Vector DB
(Qwen 4bit) (Git, DB,    (Qdrant)
 app/llm     Files, API)  app/vectordb
             app/mcp
                   │
                   ▼
             Evaluation Layer         app/evaluation
                   │
                   ▼
             Logs + Metrics           app/observability
```

## Layout

```
app/
  main.py            FastAPI app + lifespan (loads models once)
  config.py          Typed settings (pydantic-settings)
  api/               routes + request/response schemas
  orchestrator/      router (lexical fast-path + LLM classifier) + orchestrator
  skills/            base contract, product_search_skill, rag_skill, sql_skill, coding_skill
  llm/               LocalLLM (Qwen3-8B, 4-bit NF4) + prompt library
  vectordb/          embedder + Qdrant store behind a retrieval interface
  mcp/               MCP client manager (Git / Filesystem / DB / HTTP API)
  evaluation/        online evaluator -> structured logs
  observability/     structlog JSON logging + Prometheus metrics
evals/               deepeval suites: test_tool_usage / test_faithfulness / test_latency + goldens
                     (named 'evals' not 'deepeval' to avoid shadowing the pip package)
scripts/             init_db.py (demo SQL) + seed_kb.py (demo RAG docs)
tests/               unit tests with fakes (no GPU required)
```

## Local LLM — 4-bit quantization

`app/llm/local_llm.py` loads the model exactly as requested, with NF4 4-bit
quantization so an 8B model fits on a single consumer GPU:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir="D:/AI_Models/HuggingFace")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    cache_dir="D:/AI_Models/HuggingFace",
    quantization_config=bnb,
    torch_dtype="auto",
    device_map="auto",
)
```

Model name, cache dir and quantization toggle are all configurable via `.env`.
Two models are supported out of the box — switch by setting `LLM_MODEL_NAME`:

| Model           | 4-bit VRAM | Notes                                  |
|-----------------|-----------|-----------------------------------------|
| `Qwen/Qwen3-8B` | ~5.5 GB   | Full model; needs ≥8 GB VRAM comfortably |
| `Qwen/Qwen3-4B` | ~2.5-3 GB | Lighter; fits 6 GB VRAM (e.g. RTX 3050)  |

## Quickstart

```bash
# 0. create + activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell/cmd
# source .venv/bin/activate       # macOS/Linux

# 1. install runtime deps (add -r requirements-dev.txt for tests + deepeval)
pip install -r requirements.txt

# 2. configure
cp .env.example .env          # adjust LLM_CACHE_DIR, QDRANT_URL, etc.

# 3. start Qdrant (requires Docker Desktop running)
docker compose up -d qdrant

# 4. seed all demo data (one idempotent entrypoint)
python scripts/seed_all.py    # init_db + products (SQL+Qdrant) + KB (Qdrant)

# 5. run the API (loads the 4-bit LLM at startup)
make dev                      # uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API.

## Data model & seeding

The demo data is consistent across every store — orders reference real products
and customers, and stock lives on the product catalog. Each seeder owns a
disjoint set of tables/collections, so they never conflict and are safe to re-run.

| Seeder              | SQLite tables                | Qdrant collection      |
|---------------------|------------------------------|------------------------|
| `init_db.py`        | `customers`, `orders`        | —                      |
| `seed_products.py`  | `products` (incl. stock)     | `ecommerce_products`   |
| `seed_kb.py`        | —                            | `ecommerce_kb`         |
| `seed_all.py`       | runs all of the above in order                        ||

Relationships: `customers (id) ──< orders (customer_id, product_id) >── products (id)`.
The product catalog lives in `data/products.json` (Amazon-style, ₹ INR) — edit it
and re-run `seed_products.py` to update both the vector index and the SQL table.

## API

| Method | Path         | Purpose                                       |
|--------|--------------|-----------------------------------------------|
| POST   | `/v1/chat`   | Route + answer a support turn                 |
| POST   | `/v1/ingest` | Add documents to the RAG knowledge base       |
| GET    | `/health`    | Liveness/readiness (reports `llm_loaded`)     |
| GET    | `/metrics`   | Prometheus exposition                         |

```bash
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
  -d '{"query": "Where is my order #1024?"}' | jq
```

## Evaluation (deepeval)

Offline, LLM-judged quality gates against curated goldens in
`evals/datasets.py`. By default the **local Qwen model is the judge** (see
`evals/conftest.py`); set `ESA_EVAL_JUDGE=openai` to use a hosted judge.

Eval tooling lives in `requirements-dev.txt` (kept separate from runtime deps):

```bash
pip install -r requirements-dev.txt            # pytest + deepeval + ruff
deepeval test run evals/test_tool_usage.py     # routing + tool correctness
deepeval test run evals/test_faithfulness.py   # RAG groundedness + relevancy
deepeval test run evals/test_latency.py        # per-turn latency SLAs
```

Fast unit tests (no GPU, fully mocked) run separately:

```bash
ESA_SKIP_MODEL_LOAD=1 pytest tests -q
```

## Testing without a GPU

Set `ESA_SKIP_MODEL_LOAD=1` to boot the API without loading the LLM/embedder
(handy for CI, schema generation and smoke tests). Unit tests in `tests/` inject
fakes and never touch a model.

## Configuration

All knobs live in `.env` (see `.env.example`): model name/cache dir, 4-bit
toggle, Qdrant URL/collection, SQL database URL + read-only guard, MCP
server config path, and evaluation sampling.

## Roadmap

This is the enterprise skeleton. Feed topics in one at a time to flesh out each
layer (e.g. concrete MCP servers, streaming responses, auth, conversation memory,
guardrails, multi-skill planning).
```
