"""Tool-usage / routing correctness.

Validates that the orchestrator routes each golden query to the correct skill
and that data-backed skills actually invoke their tools (SQL execution, MCP).
Uses deepeval's ToolCorrectnessMetric where applicable plus a deterministic
routing-accuracy assertion.

Run:  deepeval test run deepeval/test_tool_usage.py
"""

from __future__ import annotations

import pytest

from app.orchestrator import get_orchestrator
from app.skills.base import SkillContext
from evals.datasets import GOLDENS

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("golden", GOLDENS, ids=lambda g: g.query[:40])
async def test_routing_selects_expected_skill(golden):
    orch = get_orchestrator()
    ctx = SkillContext(query=golden.query, request_id="eval-tool")
    resp = await orch.handle(ctx)

    assert resp.skill == golden.expected_skill, (
        f"Routed to {resp.skill!r}, expected {golden.expected_skill!r} "
        f"for query: {golden.query!r}"
    )


@pytest.mark.parametrize(
    "golden",
    [g for g in GOLDENS if g.expected_tools],
    ids=lambda g: g.query[:40],
)
async def test_expected_tools_were_used(golden):
    orch = get_orchestrator()
    ctx = SkillContext(query=golden.query, request_id="eval-tool")
    resp = await orch.handle(ctx)

    for tool in golden.expected_tools:
        assert tool in resp.tools_used, (
            f"Expected tool {tool!r} in {resp.tools_used} for {golden.query!r}"
        )


def test_tool_correctness_metric_smoke(judge_model):
    """ToolCorrectnessMetric wiring smoke test (skips if deepeval unavailable)."""
    deepeval = pytest.importorskip("deepeval")
    from deepeval.metrics import ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall

    tc = LLMTestCase(
        input="Where is my order #1024?",
        actual_output="Your order #1024 shipped on Monday.",
        tools_called=[ToolCall(name="sql.execute")],
        expected_tools=[ToolCall(name="sql.execute")],
    )
    metric = ToolCorrectnessMetric()
    metric.measure(tc)
    assert metric.score == pytest.approx(1.0)
