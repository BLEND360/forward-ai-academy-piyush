```markdown

Deployment Guide
Local Deployment (Recommended for Learning)
This project is designed to run locally. No cloud deployment needed!

Requirements
macOS, Linux, or Windows
Python 3.11+
2GB RAM
1GB disk space
Setup
See README.md for installation.

Running
# Activate environment
source venv/bin/activate

# Run pipeline
python src/complete_pipeline.py
Scheduling
macOS/Linux (cron):

# Edit crontab
crontab -e

# Add line to run daily at 9 AM
0 9 * * * cd /path/to/project && /path/to/venv/bin/python src/complete_pipeline.py
Windows (Task Scheduler):

Open Task Scheduler
Create Basic Task
Set trigger: Daily at 9 AM
Action: Start a program
Program: C:\path\to\venv\Scripts\python.exe
Arguments: src/complete_pipeline.py
Start in: C:\path\to\project
Docker (Optional)
Dockerfile:

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "src/complete_pipeline.py"]
Build and run:

docker build -t ai-agent-onboarding .
docker run -v $(pwd)/data:/app/data ai-agent-onboarding
Configuration
Environment Variables (see `.env.example`):

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` (or `LITELLM_API_KEY`) | yes* | – | API key for the LLM endpoint |
| `OPENAI_BASE_URL` (or `OPENAI_API_BASE`, `LITELLM_API_BASE`) | no | OpenAI | OpenAI-compatible endpoint |
| `LITELLM_MODEL` | no | `gpt-4o-mini` | Model name |
| `LLM_MAX_CONCURRENCY` | no | 5 | Max in-flight LLM calls per agent |
| `LLM_MAX_RETRIES` | no | 3 | Attempts per LLM call |
| `LLM_RETRY_BASE_DELAY` | no | 1.0 | First backoff delay (seconds), doubles each retry |
| `PIPELINE_DATA_DIR` | no | `data` | Root for articles/, context/, output/ |
| `PIPELINE_DB_PATH` | no | `<data>/news_agent.db` | SQLite file |
| `USE_TOOL_AGENT` | no | false | Use the tool-calling `EnhancedFilterAgent` |
| `USE_SEARCH_SKILL` | no | true | Enrich summaries through the MCP SearchSkill |
| `LOG_LEVEL` | no | INFO | DEBUG / INFO / WARNING |
| `LOG_FILE` | no | – | Also write logs to this file |

\* Either a key or a base URL must be set.

Monitoring

Logs go to stderr. To keep them, set `LOG_FILE`:

LOG_FILE=logs/pipeline.log python src/complete_pipeline.py
tail -f logs/pipeline.log

Every run ends with a stage report (`fetch / store / filter / summarize / write`,
status `ok`, `degraded` or `failed`, and duration). The process exits with code 1
if a required stage failed, so cron or a scheduler can alert on it.
Database size:

# Check database
sqlite3 data/news_agent.db "SELECT COUNT(*) FROM articles;"
Troubleshooting
API rate limits: - Reduce fetch frequency - Increase delays between calls

Out of disk space: - Clean old articles - Reduce retention period

LLM errors: - Check API key - Verify internet connection - Check API quotas ```

Evening 24 Deliverable:
✅ README updated
✅ Architecture documented
✅ Deployment guide written
✅ Professional documentation

Time used: 1.5-2 hours