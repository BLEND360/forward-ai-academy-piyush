# AI Agent Onboarding Project

Multi-agent news aggregation system with MCP integration

A production-ready AI agent pipeline that fetches, filters, summarizes, and writes AI/ML news newsletters.

## Features
- 🚀 Concurrent async fetching from multiple sources (HackerNews, RSS), with retries and per-source failure isolation
- 🤖 AI-powered filtering via LiteLLM (any OpenAI-compatible model); articles judged concurrently under a semaphore
- 🔧 Tool calling: `EnhancedFilterAgent` runs a real function-calling loop (calculator, web search)
- 🔌 MCP: SQLite database server + `SearchSkill`, used by the summarizer to add archive context
- 📝 Multi-agent pipeline (Filter → Summarize → Write) with per-stage error handling and a stage report
- 💾 SQLite storage with duplicate-URL protection
- 📊 Evaluation on a 26-case golden dataset with error analysis and a threshold sweep
- ✅ Offline test suite (no network or API key needed); measure coverage with the command below

## Quick Start

### Prerequisites

- Python 3.11+
- OpenAI-compatible API endpoint (Qwen 3.5 or other)
- API key for the custom endpoint

### Installation

```bash
# Clone repo
git clone https://github.com/your-org/ai-agent-onboarding.git
cd ai-agent-onboarding

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your API keys and LiteLLM settings

# See .env.example for every option (concurrency, retries, paths, logging)
```

### Run Complete Pipeline

```bash
# Run the complete pipeline
python src/complete_pipeline.py
# Exit code 1 if a required stage failed; a stage report is logged either way.
# Optional: USE_TOOL_AGENT=true for the tool-calling filter, LOG_FILE=logs/pipeline.log

# Output will be in:
# - data/output/newsletter.md (final newsletter)
# - data/context/ (intermediate outputs)
# - data/news_agent.db (article database)
```

### Run Individual Components

```bash
# Fetch articles only
python -m src.main

# Filter articles with AI
python src/pipeline.py

# Evaluate filtering quality (writes data/evaluation/evaluation_report.md)
python -m src.evaluation.evaluator
```
```
┌─────────────────────────────────────────────┐
│         News Sources                        │
│  HackerNews | RSS Feeds | GitHub Trending   │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
        ┌──────────────────┐
        │ Fetch Orchestrator│
        │   (Milestone 1)   │
        └──────────┬────────┘
                   │
                   ▼
            ┌──────────┐
            │ Database │ ← MCP Server
            │ (SQLite) │
            └──────────┘
                   │
                   ▼
        ┌───────────────────┐
        │  FilterAgent      │
        └──────────┬────────┘
                   │
                   ▼
        ┌───────────────────┐
        │ SummarizerAgent   │
        │  (+ SearchSkill)  │
        └──────────┬────────┘
                   │
                   ▼
        ┌───────────────────┐
        │   WriterAgent     │
        │   (Newsletter)    │
        └──────────┬────────┘
                   │
                   ▼
           📄 Newsletter.md
Project Structure
ai-agent-onboarding/
├── src/
│   ├── agents/          # AI agents
│   │   ├── base_agent.py
│   │   ├── news_filter_agent.py
│   │   ├── summarizer_agent.py
│   │   └── writer_agent.py
│   ├── fetchers/        # News fetchers
│   ├── mcp/             # MCP servers
│   │   ├── database_server.py
│   │   └── simple_client.py
│   ├── skills/          # Reusable skills
│   │   └── search_skill.py
│   ├── database/        # Database management
│   ├── evaluation/      # Evaluation framework
│   └── complete_pipeline.py
├── tests/               # Test suite
├── data/
│   ├── articles/        # Fetched articles
│   ├── context/         # Agent outputs
│   ├── output/          # Final newsletter

```
## Key Technologies

- **Python 3.11+** - Core language
- **aiohttp** - Async HTTP requests
- **LiteLLM** - OpenAI-compatible LLM abstraction
- **Qwen 3.5** - Language model (via custom endpoint)
- **MCP** - Model Context Protocol
- **SQLite** - Local database
- **pytest** - Testing framework

## LiteLLM Configuration

This project uses LiteLLM to connect with OpenAI-compatible endpoints. The agent system is configured to work with any OpenAI-compatible API that supports Qwen 3.5 (or other models).

### Required Environment Variables

- `OPENAI_API_KEY` - API key for authentication
- `OPENAI_BASE_URL` - Base URL of your OpenAI-compatible endpoint (e.g., https://your-endpoint.com/v1)
- `LITELLM_MODEL` - Model name (e.g., qwen-3.5, qwen-7b, qwen-14b)

### Optional Environment Variables

- `OPENAI_API_BASE` - Alternative to OPENAI_BASE_URL
- `LITELLM_API_KEY` - Alternative to OPENAI_API_KEY
- `LITELLM_API_BASE` - Alternative to OPENAI_BASE_URL

### How It Works

All agents inherit from `BaseAgent` which automatically:

1. Reads model and endpoint configuration from environment variables
2. Normalizes model names for OpenAI-compatible endpoints
3. Uses `litellm.acompletion()` for every call, retried with exponential backoff
4. Caps in-flight calls per agent with a semaphore (`LLM_MAX_CONCURRENCY`)
5. Runs the tool/function-calling loop in `_call_llm_with_tools()`

### Example Setup

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-qwen-endpoint.com/v1"
export LITELLM_MODEL="qwen-3.5"
python src/complete_pipeline.py
```

## Running Tests

```bash
# Run the offline suite (LLM, network and MCP are faked or local)
pytest

# With coverage
pytest --cov=src --cov-report=term-missing

# Also run tests that hit real HackerNews / RSS / GitHub
RUN_LIVE_TESTS=1 pytest
```

The offline suite covers agents (incl. retry, concurrency and the tool loop), the
pipeline's failure paths, the evaluator, the database, a real MCP round trip
(SearchSkill → stdio server → temporary SQLite file), fetchers and tools.

## Development

### Code Style

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint
pylint src/
```

### Adding New Sources

1. Create fetcher in `src/fetchers/`
2. Inherit from `BaseFetcher`
3. Implement `fetch_articles()` and `get_source_name()`
4. Register in `FetcherFactory` (or pass it to `FetchOrchestrator(fetchers=[...])`)

### Adding New MCP Tools

1. Add tool schema to MCP server
2. Implement tool function
3. Register in `@server.call_tool()`
4. Test with MCP client

## License

MIT

## Acknowledgments

Built as part of AI Agent Onboarding curriculum (v3.3).
