"""Shared pytest configuration.

Everything runs offline by default: a dummy API key is set, LLM retries
have no backoff delay, and tests marked ``live`` are skipped unless
RUN_LIVE_TESTS=1.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _offline_llm_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_RETRY_BASE_DELAY", "0")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "LITELLM_API_BASE", "LITELLM_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip_live = pytest.mark.skip(reason="live network test; set RUN_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
