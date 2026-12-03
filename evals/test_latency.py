"""Latency SLAs.

Asserts each golden turn completes within its budget end-to-end through the
orchestrator. Latency is a first-class quality signal for a support agent: a
correct answer that arrives in 40s fails the user.

We measure wall-clock around ``Orchestrator.handle`` (routing + skill + eval) and
also surface the per-turn p-latency so regressions are visible in CI logs.

Run:  deepeval test run deepeval/test_latency.py
"""

from __future__ import annotations

import time

import pytest

from app.orchestrator import get_orchestrator
from app.skills.base import SkillContext
from evals.datasets import GOLDENS

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("golden", GOLDENS, ids=lambda g: g.query[:40])
async def test_turn_within_latency_budget(golden):
    orch = get_orchestrator()
    ctx = SkillContext(query=golden.query, request_id="eval-latency")

    start = time.perf_counter()
    resp = await orch.handle(ctx)
    elapsed = time.perf_counter() - start

    print(f"[latency] {golden.expected_skill:7s} {elapsed:6.2f}s  ::  {golden.query[:50]}")

    assert elapsed <= golden.latency_budget_s, (
        f"Turn took {elapsed:.2f}s > budget {golden.latency_budget_s}s "
        f"(skill={resp.skill}) for {golden.query!r}"
    )


async def test_aggregate_p_latency_logged():
    """Run all goldens, log min/avg/max so trends are visible in CI output."""
    orch = get_orchestrator()
    timings: list[float] = []
    for g in GOLDENS:
        start = time.perf_counter()
        await orch.handle(SkillContext(query=g.query, request_id="eval-latency-agg"))
        timings.append(time.perf_counter() - start)

    timings.sort()
    avg = sum(timings) / len(timings)
    print(
        f"[latency-agg] n={len(timings)} min={timings[0]:.2f}s "
        f"avg={avg:.2f}s max={timings[-1]:.2f}s"
    )
    assert timings[-1] < 60.0, "A turn exceeded the hard 60s ceiling."
