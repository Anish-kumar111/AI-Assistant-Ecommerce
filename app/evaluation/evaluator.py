"""Online evaluation layer.

Sits at the tail of every request (see the architecture diagram: skills ->
Evaluation Layer -> Logs + Metrics). It records a structured trace of each turn
and computes lightweight, dependency-free online signals:

  * routing confidence
  * latency
  * groundedness proxy (did a context-dependent skill actually retrieve context?)

Heavy, LLM-judged metrics (faithfulness, answer-relevancy, tool-correctness) run
**offline** in the deepeval suite against golden datasets — see ``deepeval/``.
This split keeps the request path fast while still giving deep quality coverage
in CI.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.orchestrator.router import RouteDecision
from app.skills.base import SkillResult

logger = get_logger("evaluation")


@dataclass(slots=True)
class EvalRecord:
    request_id: str
    query: str
    skill: str
    route_method: str
    route_confidence: float
    latency_ms: float
    answer_chars: int
    num_contexts: int
    tools_used: list[str]
    grounded: bool                       # context-skills should have evidence
    signals: dict[str, Any] = field(default_factory=dict)


class Evaluator:
    #: Skills whose answers are expected to be grounded in retrieved evidence.
    GROUNDED_SKILLS = {"rag", "sql"}

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _should_sample(self) -> bool:
        if not self.settings.eval_enabled:
            return False
        return random.random() < self.settings.eval_sample_rate

    async def maybe_evaluate(
        self,
        *,
        request_id: str,
        query: str,
        result: SkillResult,
        route: RouteDecision,
        latency_ms: float,
    ) -> EvalRecord | None:
        if not self._should_sample():
            return None

        grounded = (
            result.skill not in self.GROUNDED_SKILLS or len(result.contexts) > 0
        )

        record = EvalRecord(
            request_id=request_id,
            query=query,
            skill=result.skill,
            route_method=route.method,
            route_confidence=route.confidence,
            latency_ms=round(latency_ms, 2),
            answer_chars=len(result.answer),
            num_contexts=len(result.contexts),
            tools_used=result.tools_used,
            grounded=grounded,
            signals={
                "low_confidence": route.confidence < 0.4,
                "empty_answer": len(result.answer.strip()) == 0,
                "ungrounded_context_skill": not grounded,
            },
        )

        # Emit as a structured log line -> shipped to Logs + Metrics backend.
        logger.info("eval.record", **asdict(record))
        return record


_evaluator: Evaluator | None = None


def get_evaluator() -> Evaluator:
    global _evaluator
    if _evaluator is None:
        _evaluator = Evaluator()
    return _evaluator
