"""DatabaseManager against a temporary SQLite file."""

import pytest

from src.database.db_manager import DatabaseManager


def row(i, source="hackernews"):
    return {
        "title": f"Article {i}",
        "url": f"https://example.com/{i}",
        "source": source,
        "published_at": f"2026-01-{i + 1:02d}T00:00:00",
        "summary": "s",
        "score": i,
    }


@pytest.fixture
async def db(tmp_path):
    manager = DatabaseManager(str(tmp_path / "nested" / "news.db"))
    await manager.initialize()
    return manager


async def test_initialize_is_idempotent(db):
    await db.initialize()
    assert await db.count_articles() == 0


async def test_insert_article_and_skip_duplicate(db):
    assert await db.insert_article(row(1)) is True
    assert await db.insert_article(row(1)) is False
    assert await db.count_articles() == 1


async def test_insert_articles_batch_counts_new_rows(db):
    assert await db.insert_articles([row(1), row(2), row(3)]) == 3
    assert await db.insert_articles([row(3), row(4)]) == 1
    assert await db.count_articles() == 4


async def test_insert_articles_empty(db):
    assert await db.insert_articles([]) == 0


async def test_query_filters_by_source_and_orders_newest_first(db):
    await db.insert_articles([row(1), row(2), row(3, source="rss")])
    hn = await db.query_articles(source="hackernews")
    assert [a["title"] for a in hn] == ["Article 2", "Article 1"]


async def test_query_respects_limit(db):
    await db.insert_articles([row(i) for i in range(5)])
    assert len(await db.query_articles(limit=2)) == 2


async def test_search_articles_matches_title_or_summary_case_insensitively(db):
    await db.insert_articles(
        [
            dict(row(1), title="New LLM released", summary=""),
            dict(row(2), title="Rust news", summary="mentions llm tooling"),
            dict(row(3), title="Cooking", summary=None),
        ]
    )
    titles = {a["title"] for a in await db.search_articles("LLM")}
    assert titles == {"New LLM released", "Rust news"}


async def test_get_sources_is_distinct_and_sorted(db):
    await db.insert_articles([row(1, "rss"), row(2, "hackernews"), row(3, "rss")])
    assert await db.get_sources() == ["hackernews", "rss"]
