"""NewsFilterAgent and EnhancedFilterAgent, fully offline."""

import asyncio

import pytest

import src.agents.base_agent as base_agent_module
from src.agents.enhanced_filter_agent import EnhancedFilterAgent
from src.agents.news_filter_agent import NewsFilterAgent
from tests.helpers import FakeAcompletion, judgment_json, llm_response, tool_call

ARTICLES_MD = """# Articles - 2026-01-01 12:00

## GPT-5 Released

**Source:** hackernews
**URL:** https://example.com/gpt5
**Published:** 2026-01-01
**Score:** 100

OpenAI ships a new model.

---

## New CSS Framework

**Source:** rss
**URL:** https://example.com/css
**Published:** 2026-01-01
**Score:** 3

Styling made easy.

---
"""


def scripted_agent(responses, threshold=6):
    """Filter agent whose LLM answers by article title."""
    agent = NewsFilterAgent(relevance_threshold=threshold)

    async def fake_call(prompt):
        for title, reply in responses.items():
            if title in prompt:
                if isinstance(reply, BaseException):
                    raise reply
                return reply
        raise AssertionError("unexpected prompt")

    agent._call_llm = fake_call
    return agent


# ------------------------------------------------------------ parsing


def test_parse_markdown_extracts_title_url_summary():
    articles = NewsFilterAgent()._parse_markdown(ARTICLES_MD)
    assert [a["title"] for a in articles] == ["GPT-5 Released", "New CSS Framework"]
    assert articles[0]["url"] == "https://example.com/gpt5"
    assert articles[0]["summary"] == "OpenAI ships a new model."


def test_parse_markdown_empty_summary_does_not_use_title():
    md = "## Only Title\n\n**URL:** https://x\n**Score:** 1\n\n---\n"
    (article,) = NewsFilterAgent()._parse_markdown(md)
    assert article["summary"] == ""


def test_parse_markdown_ignores_sections_without_heading():
    assert NewsFilterAgent()._parse_markdown("just text\n---\nmore text") == []


@pytest.mark.parametrize(
    "response",
    [
        judgment_json(True, 8),
        "```json\n" + judgment_json(True, 8) + "\n```",
        "```\n" + judgment_json(True, 8) + "\n```",
        "Sure! Here is my answer: " + judgment_json(True, 8) + " Hope that helps.",
    ],
    ids=["bare", "json-fence", "plain-fence", "with-prose"],
)
def test_parse_judgment_accepts_common_formats(response):
    judgment = NewsFilterAgent._parse_judgment(response)
    assert judgment["relevant"] is True
    assert judgment["relevance_score"] == 8


@pytest.mark.parametrize(
    "response",
    ["", "not json at all", '{"relevant": true}', "[1, 2, 3]", '{"relevant": true, "relevance_score": "high", "reasoning": "x"}'],
    ids=["empty", "prose", "missing-keys", "not-object", "bad-score"],
)
def test_parse_judgment_rejects_bad_output(response):
    with pytest.raises(ValueError):
        NewsFilterAgent._parse_judgment(response)


def test_parse_judgment_normalises_types():
    judgment = NewsFilterAgent._parse_judgment(
        '{"relevant": "true", "relevance_score": 14.6, "reasoning": 5, "key_topics": "LLM, GPT"}'
    )
    assert judgment == {
        "relevant": True,
        "relevance_score": 10,
        "reasoning": "5",
        "key_topics": ["LLM", "GPT"],
    }


def test_parse_judgment_clamps_negative_score():
    assert NewsFilterAgent._parse_judgment(judgment_json(False, -3))["relevance_score"] == 0


# ----------------------------------------------------------- decisions


@pytest.mark.parametrize(
    "relevant,score,expected",
    [(True, 6, True), (True, 5, False), (False, 9, False), (True, 10, True)],
)
def test_is_relevant_uses_flag_and_threshold(relevant, score, expected):
    agent = NewsFilterAgent(relevance_threshold=6)
    assert agent.is_relevant({"relevant": relevant, "relevance_score": score}) is expected


async def test_judge_relevance_returns_fallback_on_llm_error():
    agent = scripted_agent({"GPT": RuntimeError("timeout")})
    judgment = await agent._judge_relevance({"title": "GPT", "summary": ""})
    assert judgment["relevant"] is False
    assert judgment["error"] is True
    assert "timeout" in judgment["reasoning"]


async def test_process_keeps_only_relevant_and_counts_errors():
    agent = scripted_agent(
        {
            "GPT-5": judgment_json(True, 9, "LLM", ["LLM"]),
            "CSS": judgment_json(False, 1),
            "Broken": "garbage",
        }
    )
    articles = [
        {"title": "GPT-5", "url": "u1", "summary": ""},
        {"title": "CSS", "url": "u2", "summary": ""},
        {"title": "Broken", "url": "u3", "summary": ""},
    ]
    result = await agent._process({"articles": articles})

    assert [a["title"] for a in result["filtered_articles"]] == ["GPT-5"]
    assert result["filtered_articles"][0]["key_topics"] == ["LLM"]
    assert result["total_input"] == 3
    assert result["total_output"] == 1
    assert result["judge_errors"] == 1


async def test_process_judges_articles_concurrently():
    agent = NewsFilterAgent()
    in_flight = 0
    peak = 0

    async def slow_call(prompt):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return judgment_json(True, 7)

    agent._call_llm = slow_call
    articles = [{"title": f"t{i}", "url": f"u{i}", "summary": ""} for i in range(5)]
    await agent._process({"articles": articles})
    assert peak > 1


async def test_process_preserves_input_order():
    agent = NewsFilterAgent()

    async def call(prompt):
        await asyncio.sleep(0.02 if "first" in prompt else 0)
        return judgment_json(True, 8)

    agent._call_llm = call
    articles = [{"title": t, "url": t, "summary": ""} for t in ("first", "second")]
    result = await agent._process({"articles": articles})
    assert [a["title"] for a in result["filtered_articles"]] == ["first", "second"]


async def test_execute_end_to_end_with_files(tmp_path):
    src = tmp_path / "in.md"
    out = tmp_path / "context" / "out.md"
    src.write_text(ARTICLES_MD)

    agent = scripted_agent({"GPT-5": judgment_json(True, 9, "LLM", ["LLM"]), "CSS": judgment_json(False, 1)})
    meta = await agent.execute(str(src), str(out))

    text = out.read_text()
    assert "## GPT-5 Released" in text
    assert "**Relevance Score:** 9/10" in text
    assert "**Key Topics:** LLM" in text
    assert "New CSS Framework" not in text
    assert "**Filter Rate:** 50.0%" in text
    assert meta["result"]["total_output"] == 1


async def test_save_result_with_no_input(tmp_path):
    out = tmp_path / "out.md"
    await NewsFilterAgent()._save_result(
        {"filtered_articles": [], "total_input": 0, "total_output": 0}, str(out)
    )
    assert "**Filter Rate:** 0.0%" in out.read_text()


# -------------------------------------------------------- tool-enabled


def test_enhanced_agent_registers_tools():
    agent = EnhancedFilterAgent()
    assert set(agent.tool_functions) == {"calculator", "web_search"}
    names = [t["function"]["name"] for t in agent.completion_kwargs["tools"]]
    assert names == ["calculator", "web_search"]


async def test_enhanced_agent_runs_tool_then_parses_judgment(monkeypatch):
    fake = FakeAcompletion(
        llm_response(None, [tool_call("web_search", {"query": "Mixtral"})]),
        llm_response(judgment_json(True, 8, "searched and confirmed it is an LLM", ["LLM"])),
    )
    monkeypatch.setattr(base_agent_module.litellm, "acompletion", fake)

    agent = EnhancedFilterAgent()
    judgment = await agent._judge_relevance({"title": "Mixtral 2", "summary": ""})

    assert judgment["relevant"] is True
    assert agent.tool_call_log[0]["tool"] == "web_search"
    assert agent.tool_call_log[0]["result"]["success"] is True
    assert len(fake.calls) == 2


async def test_enhanced_agent_falls_back_when_model_fails(monkeypatch):
    monkeypatch.setattr(base_agent_module.litellm, "acompletion", FakeAcompletion(RuntimeError("503")))
    judgment = await EnhancedFilterAgent(max_retries=1)._judge_relevance({"title": "x", "summary": ""})
    assert judgment["error"] is True
