"""Prometheus metrics.

Exposed at ``GET /metrics``. Captures the golden signals (latency, traffic,
errors) plus domain-specific counters for skill routing and LLM usage.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import CollectorRegistry, Counter, Histogram

REGISTRY = CollectorRegistry()

REQUEST_COUNT = Counter(
    "esa_requests_total",
    "Total API requests.",
    labelnames=("endpoint", "status"),
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "esa_request_latency_seconds",
    "End-to-end request latency.",
    labelnames=("endpoint",),
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    registry=REGISTRY,
)

SKILL_INVOCATIONS = Counter(
    "esa_skill_invocations_total",
    "Skill invocations by name and outcome.",
    labelnames=("skill", "outcome"),
    registry=REGISTRY,
)

LLM_CALLS = Counter(
    "esa_llm_calls_total",
    "Local LLM generation calls.",
    labelnames=("model",),
    registry=REGISTRY,
)

LLM_TOKENS = Histogram(
    "esa_llm_generated_tokens",
    "Tokens generated per LLM call.",
    labelnames=("model",),
    buckets=(16, 64, 128, 256, 512, 1024, 2048),
    registry=REGISTRY,
)

LLM_LATENCY = Histogram(
    "esa_llm_latency_seconds",
    "LLM generation latency.",
    labelnames=("model",),
    buckets=(0.25, 0.5, 1, 2, 5, 10, 20, 40),
    registry=REGISTRY,
)


@contextmanager
def track_request(endpoint: str):
    """Context manager recording latency + success/failure for an endpoint."""
    start = time.perf_counter()
    status = "success"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
        REQUEST_COUNT.labels(endpoint=endpoint, status=status).inc()


def record_skill_invocation(skill: str, outcome: str) -> None:
    SKILL_INVOCATIONS.labels(skill=skill, outcome=outcome).inc()


def record_llm_call(model: str, generated_tokens: int, latency_s: float) -> None:
    LLM_CALLS.labels(model=model).inc()
    LLM_TOKENS.labels(model=model).observe(generated_tokens)
    LLM_LATENCY.labels(model=model).observe(latency_s)
