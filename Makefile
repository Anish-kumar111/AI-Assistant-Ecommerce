.PHONY: install run dev test eval lint fmt up down ingest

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
