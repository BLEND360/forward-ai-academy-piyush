"""BaseAgent: configuration, retries, concurrency limit and the tool-calling loop."""

import asyncio
import json

import pytest

import src.agents.base_agent as base_agent_module
from src.agents.base_agent import BaseAgent
from tests.helpers import FakeAcompletion, llm_response, tool_call


class EchoAgent(BaseAgent):
    """Minimal concrete agent for testing the base class."""

    async def _load_context(self, input_path):
        return {"input": input_path}

    async def _process(self, context):
        return {"text": await self._call_llm(context["input"])}

    async def _save_result(self, result, output_path):
        self.saved = (result, output_path)


@pytest.fixture
def fake_llm(monkeypatch):
    def install(*outcomes):
        fake = FakeAcompletion(*outcomes)
        monkeypatch.setattr(base_agent_module.litellm, "acompletion", fake)
        return fake

    return install


# ----------------------------------------------------------- configuration


def test_missing_credentials_raise(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        EchoAgent()


def test_api_base_prefixes_model_and_uses_dummy_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    agent = EchoAgent(model_name="qwen-3.5", api_base="http://localhost:8000/v1")
    assert agent.completion_kwargs["model"] == "openai/qwen-3.5"
    assert agent.completion_kwargs["api_key"] == "dummy-key"
    assert agent.completion_kwargs["api_base"] == "http://localhost:8000/v1"


def test_model_with_provider_prefix_is_not_changed():
    agent = EchoAgent(model_name="openai/gpt-4o-mini", api_base="http://x/v1")
    assert agent.completion_kwargs["model"] == "openai/gpt-4o-mini"


def test_model_name_from_env(monkeypatch):
    monkeypatch.setenv("LITELLM_MODEL", "my-model")
    assert EchoAgent().model_name == "my-model"


def test_tool_schemas_are_wrapped_as_functions():
    schema = {"name": "calc", "description": "math", "parameters": {"type": "object", "properties": {}}}
    agent = EchoAgent(tools=[schema])
    (tool,) = agent.completion_kwargs["tools"]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "calc"


def test_concurrency_and_retry_settings_from_env(monkeypatch):
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("LLM_MAX_RETRIES", "7")
    agent = EchoAgent()
    assert agent.max_concurrency == 2
    assert agent.max_retries == 7


# -------------------------------------------------------------- _call_llm


async def test_call_llm_returns_content(fake_llm):
    fake = fake_llm(llm_response("hello"))
    assert await EchoAgent()._call_llm("hi") == "hello"
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


async def test_call_llm_does_not_send_tools(fake_llm):
    fake = fake_llm(llm_response("ok"))
    agent = EchoAgent(tools=[{"name": "t"}])
    await agent._call_llm("hi")
    assert "tools" not in fake.calls[0]


async def test_call_llm_retries_transient_failure(fake_llm):
    fake = fake_llm(ConnectionError("blip"), llm_response("recovered"))
    assert await EchoAgent(max_retries=3)._call_llm("hi") == "recovered"
    assert len(fake.calls) == 2


async def test_call_llm_raises_after_retries_exhausted(fake_llm):
    fake = fake_llm(ConnectionError("down"))
    with pytest.raises(ConnectionError):
        await EchoAgent(max_retries=3)._call_llm("hi")
    assert len(fake.calls) == 3


async def test_llm_semaphore_limits_in_flight_calls(monkeypatch):
    in_flight = 0
    peak = 0

    async def slow(**kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return llm_response("x")

    monkeypatch.setattr(base_agent_module.litellm, "acompletion", slow)
    agent = EchoAgent(max_concurrency=2)
    await asyncio.gather(*(agent._call_llm(str(i)) for i in range(8)))
    assert peak == 2


async def test_execute_runs_template_steps(fake_llm):
    fake_llm(llm_response("done"))
    agent = EchoAgent()
    out = await agent.execute("in.md", "out.md")
    assert out["success"] is True
    assert agent.saved == ({"text": "done"}, "out.md")


# --------------------------------------------------------------- tool loop


async def test_tool_loop_executes_tool_and_returns_final_text(fake_llm):
    fake = fake_llm(
        llm_response(None, [tool_call("add", {"a": 2, "b": 3})]),
        llm_response("five"),
    )
    agent = EchoAgent(tools=[{"name": "add"}])
    agent.register_tool_function("add", lambda a, b: {"sum": a + b})

    assert await agent._call_llm_with_tools("2+3?") == "five"

    second_messages = fake.calls[1]["messages"]
    assert second_messages[1]["role"] == "assistant"
    assert second_messages[1]["tool_calls"][0]["function"]["name"] == "add"
    assert second_messages[2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "add",
        "content": json.dumps({"sum": 5}),
    }
    assert agent.tool_call_log == [{"tool": "add", "arguments": {"a": 2, "b": 3}, "result": {"sum": 5}}]


async def test_tool_loop_sends_tools_to_model(fake_llm):
    fake = fake_llm(llm_response("no tools needed"))
    agent = EchoAgent(tools=[{"name": "add"}])
    await agent._call_llm_with_tools("hi")
    assert "tools" in fake.calls[0]


async def test_tool_loop_supports_async_tools(fake_llm):
    fake_llm(llm_response(None, [tool_call("lookup", {"q": "x"})]), llm_response("done"))

    async def lookup(q):
        return {"found": q}

    agent = EchoAgent(tools=[{"name": "lookup"}])
    agent.register_tool_function("lookup", lookup)
    await agent._call_llm_with_tools("go")
    assert agent.tool_call_log[0]["result"] == {"found": "x"}


async def test_unknown_tool_reports_error_to_model(fake_llm):
    fake = fake_llm(llm_response(None, [tool_call("nope", {})]), llm_response("ok"))
    agent = EchoAgent(tools=[{"name": "x"}])
    await agent._call_llm_with_tools("go")
    tool_msg = fake.calls[1]["messages"][-1]
    assert json.loads(tool_msg["content"]) == {"success": False, "error": "Unknown tool: nope"}


async def test_tool_exception_is_returned_not_raised(fake_llm):
    fake = fake_llm(llm_response(None, [tool_call("boom", {})]), llm_response("ok"))

    def boom():
        raise RuntimeError("kaput")

    agent = EchoAgent(tools=[{"name": "boom"}])
    agent.register_tool_function("boom", boom)
    assert await agent._call_llm_with_tools("go") == "ok"
    assert "kaput" in fake.calls[1]["messages"][-1]["content"]


async def test_invalid_tool_arguments_are_reported(fake_llm):
    fake = fake_llm(llm_response(None, [tool_call("add", "{not json")]), llm_response("ok"))
    agent = EchoAgent(tools=[{"name": "add"}])
    agent.register_tool_function("add", lambda **kw: kw)
    await agent._call_llm_with_tools("go")
    assert "Invalid JSON arguments" in fake.calls[1]["messages"][-1]["content"]


async def test_tool_loop_stops_after_max_iterations(fake_llm):
    looping = llm_response(None, [tool_call("add", {"a": 1, "b": 1})])
    fake = fake_llm(looping, looping, llm_response("final"))
    agent = EchoAgent(tools=[{"name": "add"}], max_tool_iterations=2)
    agent.register_tool_function("add", lambda a, b: a + b)

    assert await agent._call_llm_with_tools("go") == "final"
    assert len(fake.calls) == 3
    assert fake.calls[-1]["tool_choice"] == "none"
