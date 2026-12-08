"""Fetchers, transformer and orchestrator without network access."""

import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

import src.fetchers.rss_fetcher as rss_module
from src.fetchers.hackernews_fetcher import HackerNewsFetcher
from src.fetchers.rss_fetcher import FeedUnavailableError, RSSFetcher
from src.orchestrator import FetchOrchestrator
from src.transformers.article_transformer import ArticleTransformer
from tests.helpers import make_article

# ------------------------------------------------------------ transformer


def test_transform_hackernews_skips_items_without_url():
    articles = ArticleTransformer().transform_hackernews(
        [
            {"title": "Has URL", "url": "https://a", "time": 0, "score": 5, "text": "body"},
            {"title": "Ask HN", "time": 0},
        ]
    )
    assert [a.title for a in articles] == ["Has URL"]
    assert articles[0].score == 5
    assert articles[0].source == "hackernews"


def test_transform_rss_skips_entries_without_link():
    articles = ArticleTransformer().transform_rss(
        [{"title": "ok", "link": "https://a", "published": "2026-01-02"}, {"title": "no link"}]
    )
    assert len(articles) == 1
    assert articles[0].published_at.year == 2026


def test_transformer_date_fallback():
    before = datetime.now()
    assert ArticleTransformer()._parse_date("not a date") >= before
    assert ArticleTransformer()._parse_date(None) >= before


# -------------------------------------------------------------------- RSS


def entry(**kw):
    return kw


def test_rss_parse_entry_strips_html_and_parses_date():
    fetcher = RSSFetcher("https://feed", ArticleTransformer(), Mock())
    article = fetcher._parse_entry(
        entry(title="T", link="https://x", published="Tue, 02 Jan 2026 10:00:00 GMT", summary="<p>Hi <b>there</b></p>")
    )
    assert article.summary == "Hi there"
    assert article.published_at.year == 2026
    assert article.source == "rss"


def test_rss_parse_entry_without_link_returns_none():
    assert RSSFetcher("https://feed")._parse_entry(entry(title="T")) is None


async def test_rss_fetch_parses_in_thread_and_saves(monkeypatch):
    feed = SimpleNamespace(bozo=False, entries=[entry(title="A", link="https://a"), entry(title="B")])
    monkeypatch.setattr(rss_module.feedparser, "parse", lambda url: feed)
    storage = Mock()

    articles = await RSSFetcher("https://hnrss.org/frontpage", ArticleTransformer(), storage).fetch_and_save()

    assert [a.title for a in articles] == ["A"]
    storage.save.assert_called_once()
    assert storage.save.call_args.args[1] == "rss_hnrss.org_articles.md"


async def test_rss_unreadable_feed_retries_then_raises(monkeypatch):
    calls = []

    def broken(url):
        calls.append(url)
        return SimpleNamespace(bozo=True, bozo_exception="DNS failure", entries=[])

    monkeypatch.setattr(rss_module.feedparser, "parse", broken)
    monkeypatch.setattr(rss_module, "retry_async", _no_sleep_retry(rss_module.retry_async))

    with pytest.raises(FeedUnavailableError):
        await RSSFetcher("https://down", retries=2).fetch()
    assert len(calls) == 2


def _no_sleep_retry(real):
    async def wrapper(func, *args, **kwargs):
        kwargs["base_delay"] = 0
        return await real(func, *args, **kwargs)

    return wrapper


# ------------------------------------------------------------- HackerNews


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.error:
            raise self.error

    async def json(self):
        return self.payload


class FakeSession:
    def __init__(self, routes):
        self.routes = routes  # url -> list of FakeResponse (popped in order)
        self.requested = []

    def get(self, url):
        self.requested.append(url)
        queue = self.routes[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def item_url(i):
    return f"{HackerNewsFetcher.BASE_URL}/item/{i}.json"


async def test_hn_fetch_story_filters_non_stories():
    session = FakeSession(
        {
            item_url(1): [FakeResponse({"type": "story", "url": "https://a", "title": "A"})],
            item_url(2): [FakeResponse({"type": "comment"})],
            item_url(3): [FakeResponse({"type": "story", "title": "Ask HN"})],
            item_url(4): [FakeResponse(None)],
        }
    )
    fetcher = HackerNewsFetcher(ArticleTransformer(), Mock())
    results = [await fetcher._fetch_story(session, i) for i in (1, 2, 3, 4)]
    assert results[0]["title"] == "A"
    assert results[1:] == [None, None, None]


async def test_hn_fetch_story_retries_transient_error(monkeypatch):
    import src.fetchers.hackernews_fetcher as hn_module

    monkeypatch.setattr(hn_module, "retry_async", _no_sleep_retry(hn_module.retry_async))
    session = FakeSession(
        {
            item_url(1): [
                FakeResponse(error=aiohttp.ClientError("reset")),
                FakeResponse({"type": "story", "url": "https://a", "title": "A"}),
            ]
        }
    )
    story = await HackerNewsFetcher(ArticleTransformer(), Mock())._fetch_story(session, 1)
    assert story["title"] == "A"
    assert len(session.requested) == 2


async def test_hn_fetch_story_gives_up_and_returns_none(monkeypatch):
    import src.fetchers.hackernews_fetcher as hn_module

    monkeypatch.setattr(hn_module, "retry_async", _no_sleep_retry(hn_module.retry_async))
    session = FakeSession({item_url(1): [FakeResponse(error=aiohttp.ClientError("down"))]})
    assert await HackerNewsFetcher(retries=2)._fetch_story(session, 1) is None
    assert len(session.requested) == 2


async def test_hn_fetch_transforms_and_saves(monkeypatch):
    fetcher = HackerNewsFetcher(ArticleTransformer(), Mock())
    monkeypatch.setattr(fetcher, "_fetch_top_story_ids", AsyncMock(return_value=[1, 2, 3]))
    monkeypatch.setattr(
        fetcher,
        "_fetch_stories",
        AsyncMock(return_value=[{"title": "A", "url": "https://a", "time": 0}]),
    )

    articles = await fetcher.fetch_and_save(limit=2)

    fetcher._fetch_stories.assert_awaited_once_with([1, 2])
    assert [a.title for a in articles] == ["A"]
    fetcher.storage.save.assert_called_once()


async def test_hn_fetch_returns_empty_when_ids_unavailable(monkeypatch):
    fetcher = HackerNewsFetcher(ArticleTransformer(), Mock())
    monkeypatch.setattr(fetcher, "_fetch_top_story_ids", AsyncMock(return_value=[]))
    assert await fetcher.fetch() == []


async def test_hn_fetch_articles_is_the_same_as_fetch(monkeypatch):
    fetcher = HackerNewsFetcher(ArticleTransformer(), Mock())
    monkeypatch.setattr(fetcher, "fetch", AsyncMock(return_value=["x"]))
    assert await fetcher.fetch_articles() == ["x"]


# ----------------------------------------------------------- orchestrator


def fake_fetcher(name, articles=None, error=None, delay=0.0):
    fetcher = Mock()
    fetcher.get_source_name.return_value = name

    async def fetch_and_save():
        await asyncio.sleep(delay)
        if error:
            raise error
        return articles or []

    fetcher.fetch_and_save = fetch_and_save
    return fetcher


async def test_orchestrator_runs_fetchers_concurrently():
    fetchers = [fake_fetcher(f"s{i}", [make_article(i)], delay=0.1) for i in range(3)]
    loop = asyncio.get_running_loop()
    start = loop.time()
    articles = await FetchOrchestrator(fetchers=fetchers, storage=Mock()).fetch_all()
    assert len(articles) == 3
    assert loop.time() - start < 0.25  # sequential would take >= 0.3s


async def test_orchestrator_isolates_failing_source():
    orchestrator = FetchOrchestrator(
        fetchers=[fake_fetcher("good", [make_article(1)]), fake_fetcher("bad", error=RuntimeError("503"))],
        storage=Mock(),
    )
    articles = await orchestrator.fetch_all()
    assert [a.title for a in articles] == ["Article 1"]
    assert orchestrator.failures == {"bad": "503"}


async def test_orchestrator_all_sources_failing_returns_empty():
    orchestrator = FetchOrchestrator(
        fetchers=[fake_fetcher("a", error=RuntimeError("x")), fake_fetcher("b", error=RuntimeError("y"))],
        storage=Mock(),
    )
    assert await orchestrator.fetch_all() == []
    assert set(orchestrator.failures) == {"a", "b"}


async def test_orchestrator_deduplicates_by_url():
    dup = make_article(1)
    orchestrator = FetchOrchestrator(
        fetchers=[fake_fetcher("a", [dup, make_article(2)]), fake_fetcher("b", [make_article(1, title="Same URL")])],
        storage=Mock(),
    )
    articles = await orchestrator.fetch_all()
    assert [a.url for a in articles] == ["https://example.com/1", "https://example.com/2"]


def test_orchestrator_builds_default_fetchers():
    orchestrator = FetchOrchestrator(storage=Mock())
    defaults = orchestrator._build_default_fetchers()
    assert [f.get_source_name() for f in defaults] == ["hackernews", "rss"]
