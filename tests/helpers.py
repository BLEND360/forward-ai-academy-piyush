"""Test doubles shared across the offline test suite."""

import json
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from src.models.article import Article


def make_article(i: int = 0, **overrides) -> Article:
    data = dict(
        title=f"Article {i}",
        url=f"https://example.com/{i}",
        published_at=datetime(2026, 1, 1, 12, 0),
        source="test",
        summary=f"Summary {i}",
        score=i,
    )
    data.update(overrides)
    return Article(**data)


def llm_response(content: Optional[str] = "", tool_calls: Optional[List[Any]] = None):
    """Shape of a litellm completion response."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def tool_call(name: str, arguments: Dict[str, Any] | str, call_id: str = "call_1"):
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=args))


def judgment_json(relevant: bool, score: int, reasoning: str = "r", topics=None) -> str:
    return json.dumps(
        {
            "relevant": relevant,
            "relevance_score": score,
            "reasoning": reasoning,
            "key_topics": topics or [],
        }
    )


class FakeAcompletion:
    """Replaces litellm.acompletion: returns queued responses / raises queued errors."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: List[Dict[str, Any]] = []

    async def __call__(self, **kwargs):
        # Snapshot messages: the caller keeps appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
