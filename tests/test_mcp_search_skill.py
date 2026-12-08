"""End-to-end MCP round trip: SearchSkill -> stdio MCP server -> temporary SQLite DB.

Runs offline: the server is started as a local subprocess.
"""

import pytest

from src.database.db_manager import DatabaseManager
from src.skills.search_skill import SearchSkill


@pytest.fixture
async def seeded_db(tmp_path):
    db = DatabaseManager(str(tmp_path / "news.db"))
    await db.initialize()
    await db.insert_articles(
        [
            {"title": "New LLM beats benchmarks", "url": "https://a", "source": "hackernews",
             "published_at": "2026-01-02T00:00:00", "summary": "language model"},
            {"title": "Rust 2.0", "url": "https://b", "source": "rss",
             "published_at": "2026-01-01T00:00:00", "summary": None},
        ]
    )
    return db


async def test_search_skill_finds_matches_through_mcp(seeded_db):
    result = await SearchSkill(db_path=seeded_db.db_path).search("llm", limit=5)
    assert result["success"] is True, result
    assert result["total"] == 1
    assert result["articles"][0]["title"] == "New LLM beats benchmarks"


async def test_search_skill_matches_summary_and_handles_null_summary(seeded_db):
    result = await SearchSkill(db_path=seeded_db.db_path).search("language model")
    assert result["success"] is True, result
    assert [a["url"] for a in result["articles"]] == ["https://a"]


async def test_search_skill_reports_failure_instead_of_raising(tmp_path, monkeypatch):
    skill = SearchSkill(db_path=str(tmp_path / "x.db"), timeout=10)
    skill.server_params.args = ["-c", "import sys; sys.exit(3)"]  # server dies immediately
    result = await skill.search("anything")
    assert result["success"] is False
    assert result["articles"] == []
