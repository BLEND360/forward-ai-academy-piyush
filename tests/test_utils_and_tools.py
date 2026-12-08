"""retry_async, RateLimiter, tools and the fetcher factory."""

import asyncio
from unittest.mock import Mock

import pytest

import src.utils.retry as retry_module
from src.factories.fetcher_factory import FetcherFactory
from src.fetchers.rss_fetcher import RSSFetcher
from src.tools.calculator import calculator
from src.tools.web_search import web_search
from src.utils.rate_limiter import RateLimiter
from src.utils.retry import retry_async


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []

    async def fake_sleep(delay):
        recorded.append(delay)

    monkeypatch.setattr(retry_module.asyncio, "sleep", fake_sleep)
    return recorded


def flaky(failures, exc=ConnectionError):
    state = {"calls": 0}

    async def func(value="ok"):
        state["calls"] += 1
        if state["calls"] <= failures:
            raise exc(f"fail {state['calls']}")
        return value

    func.state = state
    return func


# ------------------------------------------------------------------ retry


async def test_retry_returns_first_success_without_sleeping(sleeps):
    func = flaky(0)
    assert await retry_async(func, "v") == "v"
    assert func.state["calls"] == 1
    assert sleeps == []


async def test_retry_recovers_after_failures(sleeps):
    func = flaky(2)
    assert await retry_async(func, attempts=3) == "ok"
    assert func.state["calls"] == 3


async def test_retry_backoff_doubles_and_caps(sleeps):
    with pytest.raises(ConnectionError):
        await retry_async(flaky(10), attempts=5, base_delay=1.0, max_delay=3.0)
    assert sleeps == [1.0, 2.0, 3.0, 3.0]


async def test_retry_reraises_last_error(sleeps):
    with pytest.raises(ConnectionError, match="fail 3"):
        await retry_async(flaky(5), attempts=3)


async def test_retry_does_not_retry_unlisted_exceptions(sleeps):
    func = flaky(1, exc=KeyError)
    with pytest.raises(KeyError):
        await retry_async(func, attempts=3, retry_on=(ConnectionError,))
    assert func.state["calls"] == 1


async def test_retry_rejects_zero_attempts():
    with pytest.raises(ValueError):
        await retry_async(flaky(0), attempts=0)


# ----------------------------------------------------------- rate limiter


async def test_rate_limiter_caps_concurrency():
    limiter = RateLimiter(max_concurrent=2)
    in_flight = 0
    peak = 0

    async def task():
        nonlocal in_flight, peak
        async with limiter:
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1

    await asyncio.gather(*(task() for _ in range(6)))
    assert peak == 2


async def test_rate_limiter_execute_returns_result():
    async def work():
        return 42

    assert await RateLimiter(1).execute(work()) == 42


# ------------------------------------------------------------------ tools


@pytest.mark.parametrize("expr,expected", [("2 + 2", 4), ("10 * 5 + 3", 53), ("2 ** 10", 1024)])
def test_calculator_evaluates(expr, expected):
    assert calculator(expr) == {"success": True, "result": expected, "expression": expr}


@pytest.mark.parametrize("expr", ["1 / 0", "invalid", "__import__('os').getcwd()", "open('x')"])
def test_calculator_rejects_bad_or_unsafe_input(expr):
    assert calculator(expr)["success"] is False


def test_web_search_returns_requested_number_of_results():
    result = web_search("AI news", num_results=2)
    assert result["success"] is True
    assert len(result["results"]) == 2
    assert result["query"] == "AI news"


# ---------------------------------------------------------------- factory


def test_factory_rss_requires_feed_url():
    with pytest.raises(ValueError, match="feed_url"):
        FetcherFactory.create("rss", Mock(), Mock())


def test_factory_creates_rss_with_url():
    fetcher = FetcherFactory.create("rss", Mock(), Mock(), feed_url="https://feed")
    assert isinstance(fetcher, RSSFetcher)
    assert fetcher.feed_url == "https://feed"


def test_factory_unknown_type():
    with pytest.raises(ValueError, match="Unknown"):
        FetcherFactory.create("myspace", Mock(), Mock())


def test_factory_register_extends_without_modification(monkeypatch):
    monkeypatch.setattr(FetcherFactory, "_fetchers", dict(FetcherFactory._fetchers))

    class DummyFetcher:
        def __init__(self, transformer, storage):
            self.storage = storage

    FetcherFactory.register("dummy", DummyFetcher)
    assert "dummy" in FetcherFactory.get_available_types()
    assert isinstance(FetcherFactory.create("dummy", Mock(), Mock()), DummyFetcher)
