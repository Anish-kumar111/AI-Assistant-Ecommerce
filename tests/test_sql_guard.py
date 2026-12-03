"""SQL safety-guard unit tests."""

from __future__ import annotations

import pytest

from app.skills.sql_skill import SQLGuardError, SQLSkill
from tests.conftest import FakeLLM


def _skill():
    return SQLSkill(llm=FakeLLM())


def test_guard_allows_select_and_injects_limit():
    skill = _skill()
    out = skill._guard("SELECT * FROM orders WHERE id = 1")
    assert out.lower().startswith("select")
    assert "limit" in out.lower()


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE orders SET status = 'x'",
        "DROP TABLE orders",
        "INSERT INTO orders VALUES (1)",
    ],
)
def test_guard_blocks_writes(sql):
    skill = _skill()
    with pytest.raises(SQLGuardError):
        skill._guard(sql)


def test_guard_blocks_multiple_statements():
    skill = _skill()
    with pytest.raises(SQLGuardError):
        skill._guard("SELECT 1; SELECT 2")


def test_guard_requires_select_first():
    skill = _skill()
    with pytest.raises(SQLGuardError):
        skill._guard("WITH x AS (SELECT 1) DELETE FROM x")


def test_sanitize_strips_markdown_fence():
    skill = _skill()
    assert skill._sanitize("```sql\nSELECT 1\n```") == "SELECT 1"
