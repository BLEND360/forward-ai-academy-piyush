"""Test Liskov Substitution Principle."""

import pytest

from src.fetchers.github_trending_fetcher import GitHubTrendingFetcher
from src.fetchers.hackernews_fetcher import HackerNewsFetcher
from src.fetchers.rss_fetcher import RSSFetcher
from src.storage.markdown_storage import MarkdownStorage
from src.transformers.article_transformer import ArticleTransformer

# Hits real HackerNews/RSS/GitHub endpoints.
pytestmark = pytest.mark.live


@pytest.mark.asyncio
async def test_all_fetchers_substitutable():
    """
    Test that all fetchers can be used interchangeably.

    This proves Liskov Substitution Principle.
    """
    transformer = ArticleTransformer()
    storage = MarkdownStorage("data/test")

    # Create all fetchers
    fetchers = [
        HackerNewsFetcher(transformer, storage),
        RSSFetcher("https://hnrss.org/frontpage", transformer, storage),
        GitHubTrendingFetcher(transformer, storage),
    ]

    # Each fetcher should work identically
    for fetcher in fetchers:
        # Should have same interface
        assert hasattr(fetcher, "fetch_articles")
        assert hasattr(fetcher, "get_source_name")
        assert hasattr(fetcher, "fetch_and_save")

        # Should return List[Article]
        articles = await fetcher.fetch_articles()
        assert isinstance(articles, list)

        # All articles should have same structure
        if articles:
            article = articles[0]
            assert hasattr(article, "title")
            assert hasattr(article, "url")
            assert hasattr(article, "source")

        # Should have source name
        source = fetcher.get_source_name()
        assert isinstance(source, str)
        assert len(source) > 0

    print("✅ All fetchers are substitutable!")
