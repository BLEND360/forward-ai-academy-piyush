"""Base class for AI agents."""

import asyncio
import inspect
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import litellm

from src.utils.retry import retry_async

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Base class for all AI agents.

    Implements Template Method pattern:
    - execute() orchestrates the workflow
    - Subclasses implement specific steps

    Every LLM call goes through ``_complete``, which:
    - bounds concurrent calls with a semaphore (LLM_MAX_CONCURRENCY, default 5)
    - retries transient failures with exponential backoff (LLM_MAX_RETRIES, default 3)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_concurrency: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_base_delay: Optional[float] = None,
        max_tool_iterations: int = 5,
    ):
        """
        Initialize agent.

        Args:
            model_name: LiteLLM model name, such as an OpenAI-compatible model.
            api_key: Optional API key override.
            api_base: Optional OpenAI-compatible base URL override.
            tools: Tool schemas ({name, description, parameters}) offered to the model.
            max_concurrency: Max in-flight LLM calls for this agent.
            max_retries: Attempts per LLM call (including the first).
            retry_base_delay: First backoff delay in seconds.
            max_tool_iterations: Max model/tool round trips per tool-enabled call.
        """
        self.model_name = (
            model_name
            or os.getenv("LITELLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        self.api_key = api_key
        self.api_base = api_base
        self.tools = tools or []
        self.model = None
        self.tool_functions: Dict[str, Callable[..., Any]] = {}
        self.tool_call_log: List[Dict[str, Any]] = []
        self.completion_kwargs: Dict[str, Any] = {}

        self.max_concurrency = max_concurrency or int(os.getenv("LLM_MAX_CONCURRENCY", "5"))
        self.max_retries = max_retries or int(os.getenv("LLM_MAX_RETRIES", "3"))
        self.retry_base_delay = (
            retry_base_delay
            if retry_base_delay is not None
            else float(os.getenv("LLM_RETRY_BASE_DELAY", "1.0"))
        )
        self.max_tool_iterations = max_tool_iterations
        self._llm_semaphore = asyncio.Semaphore(self.max_concurrency)

        self._configure_model()

    def _configure_model(self):
        """Configure LiteLLM for an OpenAI-compatible endpoint."""
        api_key = (
            self.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LITELLM_API_KEY")
        )
        api_base = (
            self.api_base
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or os.getenv("LITELLM_API_BASE")
        )

        if not api_key and not api_base:
            raise ValueError(
                "OPENAI_API_KEY (or LITELLM_API_KEY) not found in environment and no api_key override was provided"
            )

        if not api_key:
            api_key = "dummy-key"

        normalized_model = self.model_name
        if api_base and "/" not in normalized_model:
            normalized_model = f"openai/{normalized_model}"

        self.model = normalized_model
        self.completion_kwargs = {
            "model": normalized_model,
            "api_key": api_key,
        }

        if self.tools:
            self.completion_kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool_schema["name"],
                        "description": tool_schema.get("description", ""),
                        "parameters": tool_schema.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    },
                }
                for tool_schema in self.tools
            ]

        if api_base:
            self.completion_kwargs["api_base"] = api_base

    def register_tool_function(self, name: str, function: Callable[..., Any]):
        """Register actual function for a tool."""
        self.tool_functions[name] = function

    async def execute(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Execute agent workflow (Template Method).

        Steps:
        1. Load input context
        2. Process with LLM
        3. Save results

        Args:
            input_path: Path to input markdown file
            output_path: Path to save output

        Returns:
            Result metadata
        """
        name = self.__class__.__name__
        logger.info("%s starting (input=%s)", name, input_path)

        context = await self._load_context(input_path)
        result = await self._process(context)
        await self._save_result(result, output_path)

        logger.info("%s complete (output=%s)", name, output_path)

        return {
            "input_path": input_path,
            "output_path": output_path,
            "success": True,
            "result": result,
        }

    @abstractmethod
    async def _load_context(self, input_path: str) -> Dict[str, Any]:
        """Load input context. Subclasses implement how to read their input."""

    @abstractmethod
    async def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Process context with LLM. Subclasses implement their specific logic."""

    @abstractmethod
    async def _save_result(self, result: Dict[str, Any], output_path: str):
        """Save processing result. Subclasses implement how to save their output."""

    # ------------------------------------------------------------------ LLM

    async def _complete(
        self,
        messages: List[Dict[str, Any]],
        use_tools: bool = False,
        **extra: Any,
    ):
        """Send one completion request, bounded by the semaphore and retried."""
        kwargs = dict(self.completion_kwargs)
        if not use_tools:
            kwargs.pop("tools", None)
        kwargs.update(extra)

        async def _once():
            async with self._llm_semaphore:
                return await litellm.acompletion(messages=messages, **kwargs)

        return await retry_async(
            _once,
            attempts=self.max_retries,
            base_delay=self.retry_base_delay,
            description=f"{self.__class__.__name__} LLM call",
        )

    @staticmethod
    def _extract_text(response) -> str:
        """Pull the text content out of a completion response."""
        choice = response.choices[0]
        message = getattr(choice, "message", None)

        if message and getattr(message, "content", None):
            return message.content

        if getattr(choice, "text", None):
            return choice.text

        return ""

    async def _call_llm(self, prompt: str) -> str:
        """
        Call LiteLLM with a single user prompt (no tools).

        Args:
            prompt: Prompt to send

        Returns:
            LLM response text
        """
        try:
            response = await self._complete([{"role": "user", "content": prompt}])
            return self._extract_text(response)
        except Exception as e:
            logger.error("LLM call failed for %s: %s", self.__class__.__name__, e)
            raise

    async def _call_llm_with_tools(self, prompt: str) -> str:
        """
        Call the LLM with tools enabled and run the function-calling loop.

        While the model asks for tools, each requested tool is executed and
        its result is sent back as a ``tool`` message. The loop ends when the
        model answers in text, or after ``max_tool_iterations`` round trips,
        when the model is asked for a final answer without tools.
        """
        messages: List[Dict[str, Any]] = [{"role": "user", "content": prompt}]

        for _ in range(self.max_tool_iterations):
            response = await self._complete(messages, use_tools=bool(self.tools))
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                return self._extract_text(response)

            messages.append(
                {
                    "role": "assistant",
                    "content": getattr(message, "content", None) or "",
                    "tool_calls": [self._tool_call_to_dict(tc) for tc in tool_calls],
                }
            )

            for tool_call in tool_calls:
                result = await self._dispatch_tool(
                    tool_call.function.name, tool_call.function.arguments
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.function.name,
                        "content": json.dumps(result, default=str),
                    }
                )

        logger.warning(
            "%s hit max_tool_iterations=%d; requesting final answer",
            self.__class__.__name__,
            self.max_tool_iterations,
        )
        messages.append(
            {"role": "user", "content": "Give your final answer now without calling tools."}
        )
        response = await self._complete(messages, use_tools=bool(self.tools), tool_choice="none")
        return self._extract_text(response)

    @staticmethod
    def _tool_call_to_dict(tool_call) -> Dict[str, Any]:
        return {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }

    async def _dispatch_tool(self, name: str, arguments: Any) -> Dict[str, Any]:
        """Run a registered tool and return a JSON-serialisable result."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) and arguments else (arguments or {})
        except json.JSONDecodeError as e:
            result = {"success": False, "error": f"Invalid JSON arguments: {e}"}
            self.tool_call_log.append({"tool": name, "arguments": arguments, "result": result})
            logger.warning("Tool %s got invalid arguments: %s", name, arguments)
            return result

        function = self.tool_functions.get(name)
        if function is None:
            result = {"success": False, "error": f"Unknown tool: {name}"}
        else:
            try:
                result = function(**args)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as e:  # tool errors go back to the model, not up the stack
                logger.warning("Tool %s raised: %s", name, e)
                result = {"success": False, "error": str(e)}

        logger.info("Tool call %s(%s)", name, args)
        self.tool_call_log.append({"tool": name, "arguments": args, "result": result})
        return result
