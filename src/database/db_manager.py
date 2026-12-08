"""SQLite database manager for articles."""

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import aiosqlite

logger = logging.getLogger(__name__)

_INSERT_COLUMNS = "(title, url, source, published_at, summary, score, relevance_score)"


def _row(article: Dict) -> tuple:
    return (
        article["title"],
        article["url"],
        article["source"],
        article["published_at"],
        article.get("summary", ""),
        article.get("score", 0),
        article.get("relevance_score", 0),
    )


class DatabaseManager:
    """Manages SQLite database for articles."""

    def __init__(self, db_path: str = "data/news_agent.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    async def initialize(self):
        """Create tables if they don't exist."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    url TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    summary TEXT,
                    score INTEGER DEFAULT 0,
                    relevance_score INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            await db.execute("CREATE INDEX IF NOT EXISTS idx_source ON articles(source)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_published ON articles(published_at)")
            await db.commit()

        logger.info("Database initialized: %s", self.db_path)

    async def insert_article(self, article: Dict) -> bool:
        """Insert one article. Returns False if the URL already exists."""
        async with aiosqlite.connect(self.db_path) as db:
            try:
                await db.execute(
                    f"INSERT INTO articles {_INSERT_COLUMNS} VALUES (?, ?, ?, ?, ?, ?, ?)",
                    _row(article),
                )
                await db.commit()
                return True
            except sqlite3.IntegrityError:
                logger.debug("Skipping duplicate article %s", article["url"])
                return False

    async def insert_articles(self, articles: Iterable[Dict]) -> int:
        """Insert many articles in one transaction, skipping duplicate URLs.

        Returns:
            Number of rows actually inserted.
        """
        rows = [_row(a) for a in articles]
        if not rows:
            return 0

        async with aiosqlite.connect(self.db_path) as db:
            before = db.total_changes
            await db.executemany(
                f"INSERT OR IGNORE INTO articles {_INSERT_COLUMNS} VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            await db.commit()
            inserted = db.total_changes - before

        logger.info("Inserted %d new articles (%d duplicates skipped)", inserted, len(rows) - inserted)
        return inserted

    async def count_articles(self) -> int:
        """Total number of stored articles."""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT COUNT(*) FROM articles") as cursor:
                (count,) = await cursor.fetchone()
                return count

    async def search_articles(self, query: str, limit: int = 20) -> List[Dict]:
        """Case-insensitive keyword search over title and summary."""
        pattern = f"%{query.strip()}%"
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            async with db.execute(
                "SELECT * FROM articles WHERE title LIKE ? OR IFNULL(summary, '') LIKE ? "
                "ORDER BY published_at DESC LIMIT ?",
                (pattern, pattern, limit),
            ) as cursor:
                return [dict(row) for row in await cursor.fetchall()]

    async def get_sources(self) -> List[str]:
        """Distinct sources present in the database."""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT DISTINCT source FROM articles ORDER BY source") as cursor:
                return [row[0] for row in await cursor.fetchall()]

    async def query_articles(self, source: Optional[str] = None, limit: int = 50) -> List[Dict]:
        """Query articles from database."""
        query = "SELECT * FROM articles"
        params: list = []

        if source:
            query += " WHERE source = ?"
            params.append(source)

        query += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit)

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            async with db.execute(query, params) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]


async def test_db():
    """Manual check of the database."""
    db = DatabaseManager()
    await db.initialize()

    await db.insert_article(
        {
            "title": "Test Article",
            "url": "https://test.com/article1",
            "source": "test",
            "published_at": datetime.now().isoformat(),
            "summary": "Test summary",
        }
    )

    articles = await db.query_articles(limit=10)
    print(f"✅ Found {len(articles)} articles")
    for article in articles:
        print(f"  - {article['title']}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_db())
