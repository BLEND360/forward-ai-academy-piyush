"""Complete multi-agent pipeline with MCP.

Stages:
1. Fetch articles from all sources concurrently (Milestone 1)
2. Save to SQLite
3. Filter with AI (Milestone 3)
4. Summarize, enriched through the MCP SearchSkill (Milestone 4)
5. Write newsletter (Milestone 4)

Failure handling:
- Fetch fails or returns nothing → reuse the last fetched markdown if it exists.
- Database save fails → logged as degraded; filtering continues.
- Filter / summarize / write fail → PipelineError naming the stage.
"""

import asyncio
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.agents.base_agent import BaseAgent
from src.agents.enhanced_filter_agent import EnhancedFilterAgent
from src.agents.news_filter_agent import NewsFilterAgent
from src.agents.summarizer_agent import SummarizerAgent
from src.agents.writer_agent import WriterAgent
from src.database.db_manager import DatabaseManager
from src.models.article import Article
from src.orchestrator import FetchOrchestrator
from src.storage.markdown_storage import MarkdownStorage
from src.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PipelineConfig:
    """Where the pipeline reads and writes, and which optional features run."""

    data_dir: Path = Path("data")
    db_path: Optional[str] = None
    use_tool_agent: bool = False
    use_search_skill: bool = True

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        return cls(
            data_dir=Path(os.getenv("PIPELINE_DATA_DIR", "data")),
            db_path=os.getenv("PIPELINE_DB_PATH"),
            use_tool_agent=_env_flag("USE_TOOL_AGENT", False),
            use_search_skill=_env_flag("USE_SEARCH_SKILL", True),
        )

    @property
    def articles_dir(self) -> Path:
        return self.data_dir / "articles"

    @property
    def fetch_output(self) -> Path:
        return self.articles_dir / "all_articles.md"

    @property
    def filter_output(self) -> Path:
        return self.data_dir / "context" / "filtered_articles.md"

    @property
    def summary_output(self) -> Path:
        return self.data_dir / "context" / "summary.md"

    @property
    def newsletter_output(self) -> Path:
        return self.data_dir / "output" / "newsletter.md"

    @property
    def database_path(self) -> str:
        return self.db_path or str(self.data_dir / "news_agent.db")


@dataclass
class StageResult:
    name: str
    status: str  # "ok" | "degraded" | "failed"
    seconds: float
    detail: str = ""


@dataclass
class PipelineResult:
    articles_fetched: int = 0
    articles_stored: int = 0
    articles_filtered: int = 0
    newsletter_path: Optional[Path] = None
    stages: List[StageResult] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        return any(s.status != "ok" for s in self.stages)


class PipelineError(RuntimeError):
    """A required stage failed."""

    def __init__(self, stage: str, cause: BaseException, result: PipelineResult):
        super().__init__(f"Pipeline stage '{stage}' failed: {cause}")
        self.stage = stage
        self.cause = cause
        self.result = result


class NewsPipeline:
    """Runs the five stages. Every collaborator can be injected for testing."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        orchestrator: Optional[FetchOrchestrator] = None,
        storage: Optional[MarkdownStorage] = None,
        db: Optional[DatabaseManager] = None,
        filter_agent: Optional[BaseAgent] = None,
        summarizer: Optional[BaseAgent] = None,
        writer: Optional[BaseAgent] = None,
    ):
        self.config = config or PipelineConfig()
        self.storage = storage or MarkdownStorage(str(self.config.articles_dir))
        self.orchestrator = orchestrator or FetchOrchestrator(storage=self.storage)
        self.db = db or DatabaseManager(self.config.database_path)
        self.filter_agent = filter_agent or (
            EnhancedFilterAgent() if self.config.use_tool_agent else NewsFilterAgent()
        )
        self.summarizer = summarizer or SummarizerAgent(
            use_search_skill=self.config.use_search_skill,
            db_path=self.config.database_path,
        )
        self.writer = writer or WriterAgent()

    # ------------------------------------------------------------ stages

    async def _fetch(self) -> List[Article]:
        articles = await self.orchestrator.fetch_all()
        if not articles:
            raise RuntimeError("no articles returned by any source")
        self.storage.save(articles, self.config.fetch_output.name)
        return articles

    async def _store(self, articles: List[Article]) -> int:
        await self.db.initialize()
        return await self.db.insert_articles(
            {
                "title": a.title,
                "url": a.url,
                "source": a.source,
                "published_at": a.published_at.isoformat(),
                "summary": a.summary,
                "score": getattr(a, "score", 0),
            }
            for a in articles
        )

    async def _filter(self) -> Dict[str, Any]:
        return await self.filter_agent.execute(
            input_path=str(self.config.fetch_output),
            output_path=str(self.config.filter_output),
        )

    # -------------------------------------------------------------- run

    async def run(self) -> PipelineResult:
        result = PipelineResult()
        cfg = self.config

        # Stage 1: fetch (fallback to cached markdown)
        start = time.perf_counter()
        articles: List[Article] = []
        try:
            articles = await self._fetch()
            result.articles_fetched = len(articles)
            result.stages.append(StageResult("fetch", "ok", time.perf_counter() - start, f"{len(articles)} articles"))
        except Exception as e:
            elapsed = time.perf_counter() - start
            if cfg.fetch_output.exists():
                logger.warning("Fetch failed (%s); reusing cached %s", e, cfg.fetch_output)
                result.stages.append(StageResult("fetch", "degraded", elapsed, f"used cached file: {e}"))
            else:
                result.stages.append(StageResult("fetch", "failed", elapsed, str(e)))
                raise PipelineError("fetch", e, result) from e

        # Stage 2: store
        start = time.perf_counter()
        try:
            stored = await self._store(articles) if articles else 0
        except Exception as e:
            stored = e
        elapsed = time.perf_counter() - start

        if isinstance(stored, BaseException):
            logger.error("Database save failed: %s", stored)
            result.stages.append(StageResult("store", "degraded", elapsed, str(stored)))
        else:
            result.articles_stored = stored
            status = "ok" if articles else "degraded"
            detail = f"{stored} new rows" if articles else "skipped: no fresh articles"
            result.stages.append(StageResult("store", status, elapsed, detail))

        # Stage 3: filter
        start = time.perf_counter()
        try:
            filtered = await self._filter()
        except Exception as e:
            filtered = e
        elapsed = time.perf_counter() - start

        if isinstance(filtered, BaseException):
            result.stages.append(StageResult("filter", "failed", elapsed, str(filtered)))
            raise PipelineError("filter", filtered, result) from filtered

        filter_stats = filtered.get("result", {}) if isinstance(filtered, dict) else {}
        result.articles_filtered = filter_stats.get("total_output", 0)
        judge_errors = filter_stats.get("judge_errors", 0)
        result.stages.append(
            StageResult(
                "filter",
                "degraded" if judge_errors else "ok",
                elapsed,
                f"{result.articles_filtered} relevant, {judge_errors} judge errors",
            )
        )

        # Stage 4: summarize
        await self._required_stage(
            "summarize",
            self.summarizer.execute(str(cfg.filter_output), str(cfg.summary_output)),
            result,
        )

        # Stage 5: write
        await self._required_stage(
            "write",
            self.writer.execute(str(cfg.summary_output), str(cfg.newsletter_output)),
            result,
        )
        result.newsletter_path = cfg.newsletter_output

        return result

    async def _required_stage(self, name: str, coro, result: PipelineResult):
        start = time.perf_counter()
        try:
            outcome = await coro
        except Exception as e:
            result.stages.append(StageResult(name, "failed", time.perf_counter() - start, str(e)))
            logger.error("Stage %s failed: %s", name, e)
            raise PipelineError(name, e, result) from e
        result.stages.append(StageResult(name, "ok", time.perf_counter() - start))
        return outcome


async def run_complete_pipeline(config: Optional[PipelineConfig] = None) -> PipelineResult:
    """Build the pipeline from config (or environment) and run it."""
    pipeline = NewsPipeline(config or PipelineConfig.from_env())
    result = await pipeline.run()

    logger.info("Pipeline finished%s", " (degraded)" if result.degraded else "")
    for stage in result.stages:
        logger.info("  %-9s %-8s %6.2fs %s", stage.name, stage.status, stage.seconds, stage.detail)
    logger.info("Newsletter: %s", result.newsletter_path)
    return result


def main() -> int:
    load_dotenv()
    configure_logging()
    try:
        asyncio.run(run_complete_pipeline())
    except PipelineError as e:
        logger.error("%s", e)
        for stage in e.result.stages:
            logger.error("  %-9s %-8s %s", stage.name, stage.status, stage.detail)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
