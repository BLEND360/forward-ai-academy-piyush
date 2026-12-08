"""Fetch top stories from HackerNews."""

import asyncio
import logging
from typing import List, Optional

import aiohttp

from src.fetchers.base_fetcher import BaseFetcher
from src.models.article import Article
from src.storage.markdown_storage import MarkdownStorage
from src.utils.rate_limiter import RateLimiter
from src.utils.retry import retry_async

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=15)


class HackerNewsFetcher(BaseFetcher):
    BASE_URL = "https://hacker-news.firebaseio.com/v0"

    def __init__(self, transformer=None, storage=None, max_concurrent: int = 10, retries: int = 3):
        self.transformer = transformer
        self.storage = storage or MarkdownStorage()
        self.rate_limiter = RateLimiter(max_concurrent=max_concurrent)
        self.retries = retries

    async def fetch_articles(self) -> List[Article]:
        """Fetch from HackerNews API (BaseFetcher contract)."""
        return await self.fetch()

    def get_source_name(self) -> str:
        """Return source name."""
        return "hackernews"

    async def fetch(self, limit: int = 30) -> List[Article]:
        logger.info("Fetching %d stories from HackerNews", limit)

        story_ids = await self._fetch_top_story_ids()
        if not story_ids:
            return []

        raw_items = await self._fetch_stories(story_ids[:limit])

        articles = self.transformer.transform_hackernews(raw_items) if self.transformer else raw_items
        logger.info("Fetched %d HackerNews stories", len(articles))
        return articles

    async def fetch_and_save(self, limit: int = 30) -> List[Article]:
        articles = await self.fetch(limit)

        if articles:
            self.storage.save(articles, "hackernews_articles.md")

        return articles

    async def _get_json(self, session: aiohttp.ClientSession, url: str):
        """GET a JSON document, retrying transient network errors."""

        async def _once():
            async with session.get(url) as response:
                response.raise_for_status()
                return await response.json()

        return await retry_async(
            _once,
            attempts=self.retries,
            base_delay=0.5,
            retry_on=(aiohttp.ClientError, asyncio.TimeoutError),
            description=f"GET {url}",
        )

    async def _fetch_top_story_ids(self) -> List[int]:
        url = f"{self.BASE_URL}/topstories.json"

        try:
            async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
                return await self._get_json(session, url) or []
        except Exception as e:
            logger.error("Failed to fetch HackerNews story ids: %s", e)
            return []

    async def _fetch_stories(self, story_ids: List[int]) -> List[dict]:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            tasks = [self._fetch_story(session, story_id) for story_id in story_ids]
            results = await asyncio.gather(*tasks)
            return [r for r in results if r is not None]

    async def _fetch_story(self, session: aiohttp.ClientSession, story_id: int) -> Optional[dict]:
        url = f"{self.BASE_URL}/item/{story_id}.json"

        try:
            async with self.rate_limiter:
                data = await self._get_json(session, url)
        except Exception as e:
            logger.warning("Failed HackerNews story %s: %s", story_id, e)
            return None

        if not data or data.get("type") != "story" or not data.get("url"):
            return None

        return data
