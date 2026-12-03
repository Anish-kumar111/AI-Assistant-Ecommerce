"""Routing: decide which skill should handle a turn.

Two-tier strategy for speed *and* accuracy:
  1. **Lexical fast-path** — if exactly one skill's keywords match strongly, use
     it without an LLM call (cheap, deterministic).
  2. **LLM classifier** — otherwise ask the local model to classify into one
     skill and return a confidence. Falls back to a default skill on parse error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.llm import LocalLLM, get_llm
from app.llm.prompts import ROUTER_SYSTEM
from app.observability.logging import get_logger
from app.skills.base import BaseSkill

logger = get_logger(__name__)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(slots=True)
class RouteDecision:
    skill: str
    confidence: float
    reason: str
    method: str  # "lexical" | "llm" | "fallback"


class SkillRouter:
    def __init__(
        self,
        skills: dict[str, BaseSkill],
        llm: LocalLLM | None = None,
        default_skill: str = "rag",
    ) -> None:
        self.skills = skills
        self.llm = llm or get_llm()
        self.default_skill = default_skill

    def _lexical_vote(self, query: str) -> str | None:
        """Return a skill name if exactly one skill matches lexically."""
        matched = [name for name, skill in self.skills.items() if skill.matches(query)]
        if len(matched) == 1:
            return matched[0]
        return None

    async def route(self, query: str) -> RouteDecision:
        lexical = self._lexical_vote(query)
        if lexical is not None:
            logger.info("router.lexical", skill=lexical)
            return RouteDecision(lexical, confidence=0.6, reason="single lexical match",
                                 method="lexical")

        raw = await self.llm.chat(
            [
                {"role": "system", "content": ROUTER_SYSTEM},
                {"role": "user", "content": query},
            ],
            temperature=0.0,
            max_new_tokens=128,
        )
        decision = self._parse(raw)
        logger.info("router.llm", skill=decision.skill, confidence=decision.confidence)
        return decision

    def _parse(self, raw: str) -> RouteDecision:
        match = _JSON_RE.search(raw)
        if match:
            try:
                data = json.loads(match.group(0))
                skill = str(data.get("skill", self.default_skill)).lower()
                if skill not in self.skills:
                    skill = self.default_skill
                return RouteDecision(
                    skill=skill,
                    confidence=float(data.get("confidence", 0.5)),
                    reason=str(data.get("reason", "")),
                    method="llm",
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        logger.warning("router.parse_failed", raw=raw[:200])
        return RouteDecision(self.default_skill, 0.3, "fallback: unparseable", "fallback")
