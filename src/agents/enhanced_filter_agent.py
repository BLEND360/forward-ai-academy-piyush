"""News filter agent with tool use."""

import logging
from typing import Any, Dict

from src.agents.news_filter_agent import NewsFilterAgent
from src.tools.calculator import CALCULATOR_SCHEMA, calculator
from src.tools.web_search import WEB_SEARCH_SCHEMA, web_search

logger = logging.getLogger(__name__)


class EnhancedFilterAgent(NewsFilterAgent):
    """Filter agent that can call tools.

    Extends NewsFilterAgent with calculator and web search. The model may
    request tools; BaseAgent._call_llm_with_tools executes them and feeds
    the results back until the model returns its JSON judgment.
    """

    def __init__(self, **agent_kwargs: Any):
        agent_kwargs.setdefault("tools", [CALCULATOR_SCHEMA, WEB_SEARCH_SCHEMA])
        super().__init__(**agent_kwargs)

        self.register_tool_function("calculator", calculator)
        self.register_tool_function("web_search", web_search)

    def _build_prompt(self, article: Dict[str, Any]) -> str:
        return f"""You are an AI/ML news analyst with access to tools.
Article: Title: {article['title']} Summary: {article.get('summary', '')}

Judge if this is AI/ML relevant.
You can use:
- calculator: for any math calculations
- web_search: to verify claims or get context

When you are done, output ONLY JSON: {{ "relevant": true/false, "relevance_score": 1-10, "reasoning": "explanation (mention if you used tools)", "key_topics": ["topic1", "topic2"] }}"""

    async def _judge_relevance(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """Judge relevance, letting the model call tools first."""
        try:
            response = await self._call_llm_with_tools(self._build_prompt(article))
            return self._parse_judgment(response)
        except Exception as e:
            logger.warning("Could not judge %r: %s", article.get("title", "")[:60], e)
            return self._fallback_judgment(e)
