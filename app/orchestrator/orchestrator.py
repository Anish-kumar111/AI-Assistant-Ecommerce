"""Skill Orchestrator — the system's control plane.

Responsibilities:
  * own the registry of skills,
  * route each turn to the right skill (via :class:`SkillRouter`),
  * execute the skill, record metrics, and (optionally) fire the evaluation layer,
  * return a single, uniform response to the API.

The orchestrator is deliberately thin: business logic lives in skills, model
loading lives in the LLM layer. This keeps the control flow easy to reason about
and to test.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from app.config import Settings, get_settings
from app.evaluation import Evaluator, get_evaluator
from app.observability.logging import get_logger
from app.observability.metrics import record_skill_invocation
from app.orchestrator.router import RouteDecision, SkillRouter
from app.skills.base import BaseSkill, SkillContext, SkillResult

logger = get_logger(__name__)


@dataclass(slots=True)
class OrchestratorResponse:
    request_id: str
    answer: str
    skill: str
    route: dict[str, Any]
    latency_ms: float
    tools_used: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class Orchestrator:
    def __init__(
        self,
        skills: list[BaseSkill],
        router: SkillRouter | None = None,
        evaluator: Evaluator | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.skills: dict[str, BaseSkill] = {s.name: s for s in skills}
        self.router = router or SkillRouter(self.skills)
        self.evaluator = evaluator or get_evaluator()

    async def handle(self, ctx: SkillContext) -> OrchestratorResponse:
        start = time.perf_counter()

        decision: RouteDecision = await self.router.route(ctx.query)
        skill = self.skills[decision.skill]

        try:
            result: SkillResult = await skill.run(ctx)
            record_skill_invocation(decision.skill, "success")
        except Exception as exc:
            record_skill_invocation(decision.skill, "error")
            logger.error("orchestrator.skill_error", skill=decision.skill, error=str(exc))
            raise

        latency_ms = (time.perf_counter() - start) * 1000.0

        # Fire-and-forget online evaluation (sampled, non-blocking).
        await self.evaluator.maybe_evaluate(
            request_id=ctx.request_id,
            query=ctx.query,
            result=result,
            route=decision,
            latency_ms=latency_ms,
        )

        return OrchestratorResponse(
            request_id=ctx.request_id,
            answer=result.answer,
            skill=result.skill,
            route=asdict(decision),
            latency_ms=round(latency_ms, 2),
            tools_used=result.tools_used,
            metadata=result.metadata,
        )


_orchestrator: Orchestrator | None = None


def build_default_orchestrator() -> Orchestrator:
    """Wire up the standard skill set with shared singletons."""
    from app.skills import CodingSkill, ProductSearchSkill, RAGSkill, SQLSkill

    skills: list[BaseSkill] = [
        ProductSearchSkill(),
        RAGSkill(),
        SQLSkill(),
        CodingSkill(),
    ]
    return Orchestrator(skills)


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = build_default_orchestrator()
    return _orchestrator
