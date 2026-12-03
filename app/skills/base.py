"""Skill contract.

A *skill* is a focused capability (RAG, SQL, Coding). Every skill:
  * declares a stable ``name`` used for routing, metrics and eval,
  * may expose ``keywords`` for cheap rule-based pre-routing,
  * implements ``run`` to produce a :class:`SkillResult`.

Skills depend on shared resources (LLM, vector store, MCP) but never own them —
dependencies are injected, which keeps skills unit-testable with fakes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SkillContext:
    """Everything a skill needs to answer one turn."""

    query: str
    request_id: str
    history: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SkillResult:
    """Uniform skill output, consumed by the API and the evaluation layer."""

    skill: str
    answer: str
    # Retrieval/SQL/tool evidence — used by faithfulness & tool-usage eval.
    contexts: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSkill(ABC):
    #: Stable identifier (matches orchestrator routing labels).
    name: str = "base"
    #: Cheap lexical hints for rule-based routing fallback.
    keywords: tuple[str, ...] = ()

    def matches(self, query: str) -> bool:
        q = query.lower()
        return any(k in q for k in self.keywords)

    @abstractmethod
    async def run(self, ctx: SkillContext) -> SkillResult: ...
