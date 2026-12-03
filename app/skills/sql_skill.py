"""SQL skill — answers questions that need live operational data.

Pipeline: introspect schema -> LLM text-to-SQL -> safety-guard -> execute (read
only) -> LLM summarizes rows into a customer-friendly reply.

Safety: only a single ``SELECT`` is permitted. Any DML/DDL keyword aborts the
turn. When ``SQL_READ_ONLY`` is set the connection is best-effort read-only and a
``LIMIT`` is injected to bound result size.
"""

from __future__ import annotations

import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.config import Settings, get_settings
from app.llm import LocalLLM, get_llm
from app.llm.prompts import (
    SQL_ANSWER_SYSTEM,
    SQL_GEN_SYSTEM,
    sql_answer_prompt,
    sql_gen_prompt,
)
from app.observability.logging import get_logger
from app.skills.base import BaseSkill, SkillContext, SkillResult

logger = get_logger(__name__)

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|merge|replace)\b",
    re.IGNORECASE,
)
_MULTI_STATEMENT = re.compile(r";\s*\S")


class SQLGuardError(Exception):
    """Raised when generated SQL violates the read-only safety policy."""


class SQLSkill(BaseSkill):
    name = "sql"
    keywords = (
        "order", "tracking", "where is my", "status of", "inventory",
        "stock", "shipped", "delivery", "invoice", "#",
    )

    def __init__(
        self,
        llm: LocalLLM | None = None,
        settings: Settings | None = None,
        max_rows: int = 50,
    ) -> None:
        self.llm = llm or get_llm()
        self.settings = settings or get_settings()
        self.max_rows = max_rows
        self._engine: AsyncEngine | None = None

    def _get_engine(self) -> AsyncEngine:
        if self._engine is None:
            self._engine = create_async_engine(self.settings.sql_database_url, future=True)
        return self._engine

    async def _introspect_schema(self) -> str:
        """Return a compact textual schema to ground SQL generation."""
        engine = self._get_engine()
        async with engine.connect() as conn:
            def _reflect(sync_conn):
                from sqlalchemy import inspect

                insp = inspect(sync_conn)
                lines = []
                for tbl in insp.get_table_names():
                    cols = ", ".join(c["name"] for c in insp.get_columns(tbl))
                    lines.append(f"{tbl}({cols})")
                return "\n".join(lines)

            return await conn.run_sync(_reflect)

    @staticmethod
    def _sanitize(sql: str) -> str:
        sql = sql.strip()
        # Unwrap a fenced code block ```sql ... ``` (incl. the language tag) first,
        # before stripping stray backticks — otherwise the tag leaks through.
        fence = re.match(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", sql, flags=re.DOTALL)
        if fence:
            sql = fence.group(1)
        sql = sql.strip().strip("`").strip()
        return sql.rstrip(";").strip()

    def _guard(self, sql: str) -> str:
        if _FORBIDDEN.search(sql):
            raise SQLGuardError("Generated SQL contained a write/DDL statement.")
        if _MULTI_STATEMENT.search(sql):
            raise SQLGuardError("Multiple SQL statements are not allowed.")
        if not sql.lower().lstrip().startswith("select"):
            raise SQLGuardError("Only SELECT statements are permitted.")
        if "limit" not in sql.lower():
            sql = f"{sql} LIMIT {self.max_rows}"
        return sql

    async def run(self, ctx: SkillContext) -> SkillResult:
        schema = await self._introspect_schema()

        raw_sql = await self.llm.chat(
            [
                {"role": "system", "content": SQL_GEN_SYSTEM},
                {"role": "user", "content": sql_gen_prompt(schema, ctx.query)},
            ],
            temperature=0.0,
        )
        sql = self._sanitize(raw_sql)

        try:
            safe_sql = self._guard(sql)
        except SQLGuardError as exc:
            logger.warning("sql.guard_blocked", sql=sql, reason=str(exc))
            return SkillResult(
                skill=self.name,
                answer="I can only look up information, not modify records. "
                "Could you rephrase what you'd like to know?",
                metadata={"blocked_sql": sql, "reason": str(exc)},
            )

        engine = self._get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(text(safe_sql))
            rows = [dict(r._mapping) for r in result.fetchall()]

        answer = await self.llm.chat(
            [
                {"role": "system", "content": SQL_ANSWER_SYSTEM},
                {"role": "user", "content": sql_answer_prompt(ctx.query, rows)},
            ]
        )
        logger.info("sql.answered", rows=len(rows), request_id=ctx.request_id)
        return SkillResult(
            skill=self.name,
            answer=answer,
            contexts=[str(rows)],
            tools_used=["sql.execute"],
            metadata={"sql": safe_sql, "row_count": len(rows)},
        )
