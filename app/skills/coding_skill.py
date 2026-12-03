"""Coding skill — writes, fixes and explains code for the platform team.

Primarily an LLM capability. When the Git/Filesystem MCP servers are connected it
can enrich answers with repository context (e.g. read a file, inspect a diff)
before generating. MCP usage is recorded in ``tools_used`` for tool-usage eval.
"""

from __future__ import annotations

from app.llm import LocalLLM, get_llm
from app.llm.prompts import CODING_SYSTEM
from app.mcp import MCPManager, get_mcp_manager
from app.observability.logging import get_logger
from app.skills.base import BaseSkill, SkillContext, SkillResult

logger = get_logger(__name__)


class CodingSkill(BaseSkill):
    name = "coding"
    keywords = (
        "code", "function", "script", "bug", "error", "stack trace",
        "python", "javascript", "sql query", "api", "integrate", "regex",
        "refactor", "implement", "write a",
    )

    def __init__(
        self,
        llm: LocalLLM | None = None,
        mcp: MCPManager | None = None,
    ) -> None:
        self.llm = llm or get_llm()
        self.mcp = mcp or get_mcp_manager()

    async def _gather_repo_context(self, ctx: SkillContext) -> tuple[str, list[str]]:
        """Best-effort repo context via Git MCP; degrades gracefully if absent."""
        tools_used: list[str] = []
        context = ""
        git_tools = {t.name for t in self.mcp.list_tools(server="git")}
        if "git_status" in git_tools:
            try:
                status = await self.mcp.call_tool("git", "git_status", {})
                context = f"Current git status:\n{status}\n"
                tools_used.append("git.git_status")
            except Exception as exc:
                logger.warning("coding.git_context_failed", error=str(exc))
        return context, tools_used

    async def run(self, ctx: SkillContext) -> SkillResult:
        repo_context, tools_used = await self._gather_repo_context(ctx)
        user = f"{repo_context}\nTASK: {ctx.query}" if repo_context else ctx.query

        answer = await self.llm.chat(
            [
                {"role": "system", "content": CODING_SYSTEM},
                {"role": "user", "content": user},
            ]
        )
        logger.info("coding.answered", tools=tools_used, request_id=ctx.request_id)
        return SkillResult(
            skill=self.name,
            answer=answer,
            tools_used=tools_used,
            metadata={"used_repo_context": bool(repo_context)},
        )
