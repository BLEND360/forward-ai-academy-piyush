"""NewsPipeline: stage wiring, concurrency and failure handling, with fakes."""

import asyncio
from pathlib import Path

import pytest

from src.complete_pipeline import NewsPipeline, PipelineConfig, PipelineError
from src.database.db_manager import DatabaseManager
from src.storage.markdown_storage import MarkdownStorage
from tests.helpers import make_article


class FakeOrchestrator:
    def __init__(self, articles=None, error=None):
        self.articles = articles or []
        self.error = error

    async def fetch_all(self):
        if self.error:
            raise self.error
        return self.articles


class FakeAgent:
    """Writes a marker file so later stages have input; records timing."""

    def __init__(self, name, error=None, result=None, delay=0.0, log=None):
        self.name = name
        self.error = error
        self.result = result or {}
        self.delay = delay
        self.log = log if log is not None else []
        self.calls = []

    async def execute(self, input_path, output_path):
        self.log.append(f"{self.name}:start")
        self.calls.append((input_path, output_path))
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        assert Path(input_path).exists(), f"{self.name} input missing: {input_path}"
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(f"{self.name} output\n## Topic\n")
        self.log.append(f"{self.name}:end")
        return {"success": True, "result": self.result}


class SlowDB(DatabaseManager):
    def __init__(self, path, log, delay=0.05, error=None):
        super().__init__(path)
        self.log = log
        self.delay = delay
        self.error = error

    async def insert_articles(self, articles):
        self.log.append("store:start")
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        n = await super().insert_articles(articles)
        self.log.append("store:end")
        return n


def build(tmp_path, *, orchestrator=None, db_error=None, filter_error=None, summarize_error=None,
          write_error=None, filter_result=None):
    log = []
    config = PipelineConfig(data_dir=tmp_path)
    pipeline = NewsPipeline(
        config=config,
        orchestrator=orchestrator or FakeOrchestrator([make_article(1), make_article(2)]),
        storage=MarkdownStorage(str(config.articles_dir)),
        db=SlowDB(config.database_path, log, error=db_error),
        filter_agent=FakeAgent("filter", filter_error, filter_result or {"total_output": 1, "judge_errors": 0}, delay=0.05, log=log),
        summarizer=FakeAgent("summarize", summarize_error, log=log),
        writer=FakeAgent("write", write_error, log=log),
    )
    return pipeline, log


def statuses(result):
    return {s.name: s.status for s in result.stages}


async def test_happy_path_runs_all_stages(tmp_path):
    pipeline, _ = build(tmp_path)
    result = await pipeline.run()

    assert statuses(result) == {"fetch": "ok", "store": "ok", "filter": "ok", "summarize": "ok", "write": "ok"}
    assert result.articles_fetched == 2
    assert result.articles_stored == 2
    assert result.articles_filtered == 1
    assert result.newsletter_path == tmp_path / "output" / "newsletter.md"
    assert result.newsletter_path.exists()
    assert not result.degraded


async def test_stages_use_configured_paths(tmp_path):
    pipeline, _ = build(tmp_path)
    await pipeline.run()
    cfg = pipeline.config
    assert pipeline.filter_agent.calls == [(str(cfg.fetch_output), str(cfg.filter_output))]
    assert pipeline.summarizer.calls == [(str(cfg.filter_output), str(cfg.summary_output))]
    assert pipeline.writer.calls == [(str(cfg.summary_output), str(cfg.newsletter_output))]
    assert cfg.fetch_output.exists()


async def test_store_and_filter_run_concurrently(tmp_path):
    pipeline, log = build(tmp_path)
    await pipeline.run()
    # both started before either finished
    assert log.index("filter:start") < log.index("store:end")
    assert log.index("store:start") < log.index("filter:end")


async def test_rerun_skips_duplicate_rows(tmp_path):
    pipeline, _ = build(tmp_path)
    await pipeline.run()
    second = await pipeline.run()
    assert second.articles_stored == 0
    assert await pipeline.db.count_articles() == 2


async def test_fetch_failure_uses_cached_articles(tmp_path):
    cached = tmp_path / "articles" / "all_articles.md"
    cached.parent.mkdir(parents=True)
    cached.write_text("## cached\n")

    pipeline, _ = build(tmp_path, orchestrator=FakeOrchestrator(error=ConnectionError("offline")))
    result = await pipeline.run()

    assert statuses(result)["fetch"] == "degraded"
    assert statuses(result)["store"] == "degraded"
    assert statuses(result)["write"] == "ok"
    assert result.degraded


async def test_empty_fetch_counts_as_failure(tmp_path):
    pipeline, _ = build(tmp_path, orchestrator=FakeOrchestrator([]))
    with pytest.raises(PipelineError) as exc:
        await pipeline.run()
    assert exc.value.stage == "fetch"


async def test_fetch_failure_without_cache_raises(tmp_path):
    pipeline, _ = build(tmp_path, orchestrator=FakeOrchestrator(error=ConnectionError("offline")))
    with pytest.raises(PipelineError) as exc:
        await pipeline.run()
    assert exc.value.stage == "fetch"
    assert statuses(exc.value.result) == {"fetch": "failed"}


async def test_database_failure_is_not_fatal(tmp_path):
    pipeline, _ = build(tmp_path, db_error=RuntimeError("disk full"))
    result = await pipeline.run()
    assert statuses(result)["store"] == "degraded"
    assert statuses(result)["write"] == "ok"


async def test_filter_judge_errors_mark_stage_degraded(tmp_path):
    pipeline, _ = build(tmp_path, filter_result={"total_output": 0, "judge_errors": 3})
    result = await pipeline.run()
    assert statuses(result)["filter"] == "degraded"


@pytest.mark.parametrize("stage", ["filter", "summarize", "write"])
async def test_required_stage_failure_raises_with_stage_name(tmp_path, stage):
    pipeline, _ = build(tmp_path, **{f"{stage}_error": RuntimeError(f"{stage} broke")})
    with pytest.raises(PipelineError) as exc:
        await pipeline.run()
    assert exc.value.stage == stage
    assert statuses(exc.value.result)[stage] == "failed"
    assert f"{stage} broke" in str(exc.value)


def test_config_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PIPELINE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("USE_TOOL_AGENT", "yes")
    monkeypatch.setenv("USE_SEARCH_SKILL", "0")
    cfg = PipelineConfig.from_env()
    assert cfg.data_dir == tmp_path
    assert cfg.use_tool_agent is True
    assert cfg.use_search_skill is False
    assert cfg.database_path == str(tmp_path / "news_agent.db")


def test_default_pipeline_picks_agents_from_config(tmp_path):
    from src.agents.enhanced_filter_agent import EnhancedFilterAgent

    pipeline = NewsPipeline(PipelineConfig(data_dir=tmp_path, use_tool_agent=True, use_search_skill=False))
    assert isinstance(pipeline.filter_agent, EnhancedFilterAgent)
    assert pipeline.summarizer.search_skill is None
