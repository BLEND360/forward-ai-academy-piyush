"""Orchestrate multiple news fetchers."""

import asyncio
import logging
from typing import Dict, List, Optional

from src.fetchers.base_fetcher import BaseFetcher
from src.fetchers.hackernews_fetcher import HackerNewsFetcher
from src.fetchers.rss_fetcher import RSSFetcher
from src.models.article import Article
from src.storage.base_storage import ArticleStorage
from src.storage.markdown_storage import MarkdownStorage
from src.transformers.article_transformer import ArticleTransformer

logger = logging.getLogger(__name__)


class FetchOrchestrator:
    """
    Orchestrates multiple fetchers.

    Follows Dependency Inversion Principle:
    - Depends on abstractions (BaseFetcher, ArticleStorage)
    - Dependencies injected via constructor

    All fetchers run concurrently. A failing source is logged and recorded in
    ``self.failures``; the other sources still return their articles.
    """

    def __init__(
        self,
        transformer: Optional[ArticleTransformer] = None,
        storage: Optional[ArticleStorage] = None,
        fetchers: Optional[List[BaseFetcher]] = None,
    ):
        self.transformer = transformer or ArticleTransformer()
        self.storage = storage or MarkdownStorage("data/articles")
        self.fetchers = fetchers or []
        self.failures: Dict[str, str] = {}

    def _build_default_fetchers(self) -> List[BaseFetcher]:
        """Create the default set of fetchers."""
        return [
            HackerNewsFetcher(self.transformer, self.storage),
            RSSFetcher("https://hnrss.org/frontpage", self.transformer, self.storage),
        ]

    @staticmethod
    def _source_name(fetcher) -> str:
        try:
            return str(fetcher.get_source_name())
        except Exception:
            return fetcher.__class__.__name__

    async def fetch_all(self) -> List[Article]:
        """Fetch from all sources concurrently, de-duplicated by URL."""
        if not self.fetchers:
            self.fetchers = self._build_default_fetchers()

        self.failures = {}
        results = await asyncio.gather(
            *(fetcher.fetch_and_save() for fetcher in self.fetchers),
            return_exceptions=True,
        )

        all_articles: List[Article] = []
        seen_urls = set()

        for fetcher, result in zip(self.fetchers, results):
            name = self._source_name(fetcher)
            if isinstance(result, BaseException):
                logger.error("Fetcher %s failed: %s", name, result)
                self.failures[name] = str(result)
                continue

            logger.info("Fetcher %s returned %d articles", name, len(result))
            for article in result:
                if article.url in seen_urls:
                    continue
                seen_urls.add(article.url)
                all_articles.append(article)

        if self.failures and len(self.failures) == len(self.fetchers):
            logger.error("All %d fetchers failed", len(self.fetchers))

        logger.info("Fetched %d unique articles from %d sources", len(all_articles), len(self.fetchers))
        return all_articles


async def main():
    """Manual test entrypoint for orchestrator module."""
    from src.utils.logging_config import configure_logging

    configure_logging()
    orchestrator = FetchOrchestrator(transformer=ArticleTransformer(), storage=MarkdownStorage())
    articles = await orchestrator.fetch_all()

    print("\n📊 Sample articles:")
    for article in articles[:5]:
        print(f"  [{article.source}] {article.title[:60]}...")


if __name__ == "__main__":
    asyncio.run(main())
