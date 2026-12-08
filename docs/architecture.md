# Architecture Documentation

## System Overview

Multi-agent AI system for news aggregation and newsletter generation.

## Design Principles

1. **SOLID Principles**
   - Single Responsibility: Each agent has one job
   - Open/Closed: Easy to add new sources/agents
   - Dependency Inversion: Agents depend on abstractions

2. **Design Patterns**
   - Template Method: BaseAgent
   - Factory: FetcherFactory
   - Strategy: Rate limiting
   - Observer: Pipeline coordination

3. **Async-First**
   - All I/O is async (blocking `feedparser` runs in a worker thread)
   - Fetchers run concurrently (`asyncio.gather`)
   - Articles are judged concurrently; topics are summarized concurrently
   - Database save and AI filtering run concurrently
   - Every LLM call is bounded by a per-agent semaphore (`LLM_MAX_CONCURRENCY`)

## Component Details

### 1. Fetchers (Milestone 1)

**Purpose:** Fetch articles from external sources

**Sources:**
- HackerNews API
- RSS feeds

**Key Features:**
- Async concurrent fetching
- Rate limiting (10 concurrent max)
- Retries with exponential backoff on network errors (`src/utils/retry.py`)
- A failing source is logged and skipped; the other sources still return
- Results de-duplicated by URL
- Markdown output

### 2. Agents (Milestones 3-4)

**BaseAgent:**
- Template Method pattern
- Consistent lifecycle: load → process → save
- LLM integration via LiteLLM (`acompletion`), retried with exponential backoff
- Tool support: `_call_llm_with_tools` runs the function-calling loop
  (model requests tool → tool runs → result sent back → final answer)

**NewsFilterAgent:**
- Filters AI/ML relevant articles
- Uses an OpenAI-compatible model (via LiteLLM) for classification
- `EnhancedFilterAgent` can call `calculator` and `web_search` tools
- Returns relevance scores
- JSON output parsing

**SummarizerAgent:**
- Groups articles by topic
- Generates topic summaries
- Enriches each topic with related archived articles via SearchSkill (MCP)

**WriterAgent:**
- Writes engaging newsletter
- Professional tone
- Structured format

### 3. MCP Integration (Milestone 4)

**Database MCP Server:**
- Provides 3 tools: query, search, get_sources
- SQLite backend
- Stdio transport

**SearchSkill:**
- High-level abstraction over MCP
- Combines database search
- Reusable across agents

### 4. Pipeline Orchestration

**Flow:**
Fetch → (Database ∥ Filter) → Summarize → Write

`src/complete_pipeline.py` — `NewsPipeline` takes every collaborator by
constructor (orchestrator, storage, db, three agents) and paths from
`PipelineConfig` (`PIPELINE_DATA_DIR`, `PIPELINE_DB_PATH`).

**Error Handling (per stage):**

| Stage | On failure |
|---|---|
| Fetch | Reuse last `data/articles/all_articles.md` if present (stage marked *degraded*), else stop |
| Database | Log and mark *degraded*; filtering continues |
| Filter | Individual bad LLM responses become "not relevant" and are counted as judge errors; a crashed stage stops the run |
| Summarize | A failed topic falls back to its list of headlines; a crashed stage stops the run |
| Write | Stop with `PipelineError` naming the stage |

A stage report (status + duration) is logged at the end of every run.

### 5. Evaluation (Milestone 5)

**Golden Dataset:**
- 26 hand-labelled examples (14 relevant, 12 not)
- Each case tagged easy / medium / hard; hard cases are deliberately borderline
- Written labelling rule stored in the dataset file

**Metrics:**
- Accuracy: Overall correctness
- Precision: Relevant accuracy
- Recall: Find all relevant
- F1: Harmonic mean
- Confusion matrix, per-difficulty breakdown, score MAE
- Threshold sweep (4–8) from the same model outputs
- Error analysis listing every false positive / false negative with the model's reasoning

## Data Flow

External APIs ↓
Fetchers (async) ↓
Markdown Files + Database ↓
FilterAgent (LLM) ↓
Filtered Markdown ↓
SummarizerAgent (LLM + SearchSkill/MCP) ↓
Summary Markdown ↓
WriterAgent (LLM) ↓
Newsletter Markdown

## Technology Choices

**Why Python?**
- Excellent async support
- Rich AI/ML ecosystem
- Easy to learn and maintain

**Why Gemini?**
- Free tier generous
- Good function calling support
- Fast inference

**Why SQLite?**
- No server required
- Perfect for local development
- Easy to deploy

**Why MCP?**
- Industry standard emerging
- Tool reusability
- LLM-agnostic

**Why Markdown?**
- Human-readable
- Git-friendly
- Easy to debug
- Flexible format

## Performance

**Metrics:**
- Fetch 30 articles: ~2-3 seconds
- Filter 30 articles: ~30-45 seconds
- Complete pipeline: ~2-3 minutes

**Bottlenecks:**
- LLM API calls (rate limited)
- Network I/O

**Optimizations:**
- Concurrent fetching
- Rate limiting
- Caching (future)

## Security

**API Keys:**
- Stored in .env (not committed)
- Loaded at runtime
- Never logged

**Input Validation:**
- URL validation
- SQL injection prevention (parameterized queries)
- LLM output parsing (safe JSON)

**Rate Limiting:**
- Prevents API abuse
- Semaphore-based
- Configurable

## Future Enhancements

1. **More Sources**
   - Twitter API
   - Reddit
   - Research papers (arXiv)

2. **Better Evaluation**
   - Larger golden dataset
   - A/B testing framework
   - Human feedback loop

3. **Deployment**
   - Docker container
   - Scheduled runs (cron)
   - Web interface

4. **Advanced Features**
   - Semantic search
   - Personalization
   - Multi-language support