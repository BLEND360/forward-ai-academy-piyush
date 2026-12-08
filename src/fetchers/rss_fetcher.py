"""Fetch articles from RSS feeds."""

import asyncio
import logging
import re
from datetime import datetime
from typing import List, Optional

import feedparser
from dateutil import parser as date_parser

from src.fetchers.base_fetcher import BaseFetcher
from src.models.article import Article
from src.utils.retry import retry_async

logger = logging.getLogger(__name__)

_HTML_TAG = re.compile(r"<.*?>")


class FeedUnavailableError(RuntimeError):
    """Raised when a feed could not be read at all."""


class RSSFetcher(BaseFetcher):
    """Fetch from RSS feed."""

    def __init__(self, feed_url: str, transformer=None, storage=None, retries: int = 3):
        super().__init__(transformer, storage)
        self.feed_url = feed_url
        self.retries = retries

    async def fetch_articles(self) -> List[Article]:
        """Fetch from RSS feed (BaseFetcher contract)."""
        return await self.fetch()

    def get_source_name(self) -> str:
        """Return source name."""
        return "rss"

    async def _parse_feed(self):
        """Parse the feed in a worker thread so the event loop is not blocked."""

        async def _once():
            feed = await asyncio.to_thread(feedparser.parse, self.feed_url)
            if getattr(feed, "bozo", False) and not feed.entries:
                raise FeedUnavailableError(
                    f"could not read feed {self.feed_url}: {getattr(feed, 'bozo_exception', 'unknown error')}"
                )
            return feed

        return await retry_async(
            _once,
            attempts=self.retries,
            base_delay=0.5,
            description=f"RSS {self.feed_url}",
        )

    async def fetch(self) -> List[Article]:
        """Fetch articles from RSS feed."""
        logger.info("Fetching RSS feed: %s", self.feed_url)

        feed = await self._parse_feed()
        articles = [a for a in (self._parse_entry(e) for e in feed.entries) if a is not None]

        logger.info("RSS fetched %d articles from %s", len(articles), self.feed_url)
        return articles

    def _parse_entry(self, entry) -> Optional[Article]:
        """Parse RSS entry to Article; returns None for unusable entries."""
        try:
            url = entry.get("link", "")
            if not url:
                return None

            published_str = entry.get("published", entry.get("updated", ""))
            published_at = datetime.now()
            if published_str:
                try:
                    published_at = date_parser.parse(published_str)
                except (ValueError, OverflowError, TypeError):
                    pass

            summary = entry.get("summary", entry.get("description", "")) or ""
            summary = _HTML_TAG.sub("", summary)[:200]

            return Article(
                title=entry.get("title", "") or "No Title",
                url=url,
                published_at=published_at,
                source="rss",
                summary=summary,
            )
        except Exception as e:
            logger.warning("Failed to parse RSS entry: %s", e)
            return None

    async def fetch_and_save(self) -> List[Article]:
        """Fetch and save articles."""
        articles = await self.fetch()

        if articles:
            feed_name = self.feed_url.split("//")[-1].split("/")[0]
            self.storage.save(articles, f"rss_{feed_name}_articles.md")

        return articles


async def test_rss():
    """Manual check of the RSS fetcher."""
    from src.storage.markdown_storage import MarkdownStorage
    from src.transformers.article_transformer import ArticleTransformer

    fetcher = RSSFetcher("https://hnrss.org/frontpage", ArticleTransformer(), MarkdownStorage())
    articles = await fetcher.fetch_and_save()

    print(f"\n📊 Fetched {len(articles)} articles")
    for article in articles[:3]:
        print(f"  - {article.title[:50]}...")


if __name__ == "__main__":
    asyncio.run(test_rss())
