.PHONY: install run dev test eval lint fmt up down ingest v1-data v1-dev v1-eval v1-eval-full vps-up vps-down vps-logs vps-stats

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest tests -q

eval:
	deepeval test run evals/

lint:
	ruff check app deepeval tests

fmt:
	ruff format app deepeval tests

up:
	docker compose up -d

down:
	docker compose down

# ── v1 assistant (OpenRouter + policy PDFs + SQLite) ───────────
v1-data:
	python scripts/build_policy_pdfs.py
	python scripts/seed_shop_db.py

v1-dev:
	uvicorn app.new.main:app --reload --port 8000

v1-eval:
	python scripts/eval_v1.py --retrieval-only

v1-eval-full:
	python scripts/eval_v1.py --judge

# ── small VPS deployment (CPU-only, 2 vCPU / 4 GB) ─────────────
VPS = docker compose -f docker-compose.vps.yml

vps-up:
	$(VPS) up -d --build

vps-down:
	$(VPS) down

vps-logs:
	$(VPS) logs -f --tail=100 assistant

vps-stats:
	docker stats --no-stream
