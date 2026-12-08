"""SummarizerAgent and WriterAgent, fully offline."""

import asyncio

import pytest

from src.agents.summarizer_agent import SummarizerAgent
from src.agents.writer_agent import NO_NEWS_TEXT, WriterAgent

FILTERED_MD = """# Filtered AI/ML Articles

**Total Input:** 3
**Total Output:** 3

---

## GPT-5 Released

**URL:** https://example.com/gpt5
**Relevance Score:** 9/10
**Reasoning:** Major LLM release
**Key Topics:** LLM, GPT

OpenAI ships a new model.

---

## Llama 4 Open Weights

**URL:** https://example.com/llama
**Relevance Score:** 8/10
**Reasoning:** Open LLM
**Key Topics:** LLM

Meta ships weights.

---

## Robot Learns Laundry

**URL:** https://example.com/robot
**Relevance Score:** 7/10
**Reasoning:** RL research
**Key Topics:**

Robots.

---
"""


class FakeSearchSkill:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.queries = []

    async def search(self, query, limit=10):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.result


def recording_llm(agent, reply="A summary.", fail_on=None):
    prompts = []

    async def call(prompt):
        prompts.append(prompt)
        if fail_on and fail_on in prompt:
            raise RuntimeError("LLM down")
        return f"  {reply}  "

    agent._call_llm = call
    return prompts


# ------------------------------------------------------------ summarizer


def test_summarizer_parses_filtered_markdown():
    articles = SummarizerAgent()._parse_markdown(FILTERED_MD)
    assert [a["title"] for a in articles] == ["GPT-5 Released", "Llama 4 Open Weights", "Robot Learns Laundry"]
    assert articles[0]["relevance"] == 9
    assert articles[0]["topics"] == "LLM, GPT"
    assert articles[2]["topics"] == ""


def test_summarizer_groups_by_first_topic():
    agent = SummarizerAgent()
    groups = agent._group_by_topic(agent._parse_markdown(FILTERED_MD))
    assert {k: len(v) for k, v in groups.items()} == {"LLM": 2, "Other": 1}


async def test_summarizer_awaits_llm_and_strips_text():
    agent = SummarizerAgent()
    recording_llm(agent)
    summary = await agent._summarize_topic("LLM", [{"title": "t", "reasoning": "r"}])
    assert summary == "A summary."


async def test_summarizer_with_no_articles_makes_no_llm_calls(tmp_path):
    agent = SummarizerAgent()
    prompts = recording_llm(agent)
    src = tmp_path / "filtered.md"
    src.write_text("# Filtered AI/ML Articles\n\n**Total Output:** 0\n\n---\n")
    out = tmp_path / "summary.md"

    await agent.execute(str(src), str(out))

    assert prompts == []
    assert "No relevant articles today" in out.read_text()


async def test_summarizer_end_to_end(tmp_path):
    agent = SummarizerAgent()
    prompts = recording_llm(agent)
    src = tmp_path / "filtered.md"
    src.write_text(FILTERED_MD)
    out = tmp_path / "summary.md"

    await agent.execute(str(src), str(out))

    text = out.read_text()
    assert "**Total Articles:** 3" in text
    assert "## LLM (2 articles)" in text
    assert "## Other (1 articles)" in text
    assert len(prompts) == 2


async def test_summarizer_runs_topics_concurrently():
    agent = SummarizerAgent()
    in_flight = 0
    peak = 0

    async def slow(prompt):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return "s"

    agent._call_llm = slow
    articles = [{"title": f"t{i}", "reasoning": "", "topics": f"Topic{i}"} for i in range(4)]
    await agent._process({"articles": articles})
    assert peak > 1


async def test_summarizer_degrades_failed_topic_to_headlines():
    agent = SummarizerAgent()
    recording_llm(agent, fail_on="Robot")
    result = await agent._process({"articles": agent._parse_markdown(FILTERED_MD)})
    assert result["failed_topics"] == ["Other"]
    assert result["summaries"]["Other"] == "- Robot Learns Laundry"
    assert result["summaries"]["LLM"] == "A summary."


async def test_summarizer_adds_search_skill_context():
    skill = FakeSearchSkill({"success": True, "total": 1, "articles": [{"title": "Older LLM story"}]})
    agent = SummarizerAgent(search_skill=skill)
    prompts = recording_llm(agent)

    await agent._summarize_topic("LLM", [{"title": "t", "reasoning": "r"}])

    assert skill.queries == ["LLM"]
    assert "Older LLM story" in prompts[0]


async def test_summarizer_skips_search_for_other_topic():
    skill = FakeSearchSkill({"success": True, "articles": [{"title": "x"}]})
    agent = SummarizerAgent(search_skill=skill)
    recording_llm(agent)
    await agent._summarize_topic("Other", [{"title": "t", "reasoning": "r"}])
    assert skill.queries == []


@pytest.mark.parametrize(
    "skill",
    [
        FakeSearchSkill(error=RuntimeError("mcp server crashed")),
        FakeSearchSkill({"success": False, "error": "db missing", "articles": []}),
    ],
    ids=["raises", "unsuccessful"],
)
async def test_summarizer_survives_search_skill_failure(skill):
    agent = SummarizerAgent(search_skill=skill)
    prompts = recording_llm(agent)
    assert await agent._summarize_topic("LLM", [{"title": "t", "reasoning": "r"}]) == "A summary."
    assert "Related articles" not in prompts[0]


def test_summarizer_search_skill_off_by_default():
    agent = SummarizerAgent()
    assert agent.search_skill is None


# ---------------------------------------------------------------- writer


async def test_writer_awaits_llm_and_saves(tmp_path):
    agent = WriterAgent()
    prompts = recording_llm(agent, reply="Hello readers!")
    src = tmp_path / "summary.md"
    src.write_text("# AI/ML Daily Digest - Summary\n\n## LLM (2 articles)\n\nBig week.\n")
    out = tmp_path / "output" / "newsletter.md"

    await agent.execute(str(src), str(out))

    text = out.read_text()
    assert text.startswith("# AI/ML Daily Newsletter - ")
    assert "Hello readers!" in text
    assert "Big week." in prompts[0]


async def test_writer_skips_llm_when_summary_has_no_topics(tmp_path):
    agent = WriterAgent()
    prompts = recording_llm(agent)
    result = await agent._process({"summary": "# AI/ML Daily Digest - Summary\n\n_No relevant articles today._\n"})
    assert prompts == []
    assert result["newsletter"] == NO_NEWS_TEXT


def test_summarizer_search_skill_uses_pipeline_database(tmp_path):
    db_file = tmp_path / "news.db"
    agent = SummarizerAgent(use_search_skill=True, db_path=str(db_file))
    assert agent.search_skill.server_params.env["NEWS_DB_PATH"] == str(db_file.resolve())
