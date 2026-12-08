"""Agent that filters articles for AI/ML relevance."""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from src.agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class NewsFilterAgent(BaseAgent):
    """Filter articles for AI/ML relevance.

    Articles are judged concurrently; the number of in-flight LLM calls is
    bounded by the BaseAgent semaphore.
    """

    def __init__(self, relevance_threshold: int = 6, **agent_kwargs: Any):
        super().__init__(**agent_kwargs)
        self.relevance_threshold = relevance_threshold  # Out of 10

    async def _load_context(self, input_path: str) -> Dict[str, Any]:
        """Load articles from a markdown file."""
        content = Path(input_path).read_text(encoding="utf-8")
        articles = self._parse_markdown(content)
        logger.info("Loaded %d articles from %s", len(articles), input_path)
        return {"articles": articles}

    def _parse_markdown(self, content: str) -> List[Dict[str, str]]:
        """Parse markdown content to extract articles."""
        articles: List[Dict[str, str]] = []

        for section in content.split("---"):
            title_match = re.search(r"^## (.+)$", section, re.MULTILINE)
            if not title_match:
                continue

            title = title_match.group(1).strip()

            url_match = re.search(r"\*\*URL:\*\* (.+)", section)
            url = url_match.group(1).strip() if url_match else ""

            lines = [
                line
                for line in section.split("\n")
                if line.strip() and not line.startswith("**") and not line.startswith("#")
            ]
            summary = lines[-1].strip() if lines else ""

            articles.append({"title": title, "url": url, "summary": summary})

        return articles

    async def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Judge all articles concurrently and keep the relevant ones."""
        articles = context["articles"]
        logger.info("Filtering %d articles (threshold %d)", len(articles), self.relevance_threshold)

        judgments = await asyncio.gather(
            *(self._judge_relevance(article) for article in articles),
            return_exceptions=True,
        )

        filtered: List[Dict[str, Any]] = []
        errors = 0

        for article, judgment in zip(articles, judgments):
            if isinstance(judgment, BaseException):
                judgment = self._fallback_judgment(judgment)
            if judgment.get("error"):
                errors += 1

            if self.is_relevant(judgment):
                filtered.append(
                    {
                        **article,
                        "relevance_score": judgment["relevance_score"],
                        "reasoning": judgment["reasoning"],
                        "key_topics": judgment.get("key_topics", []),
                    }
                )
                logger.debug("Relevant (%s): %s", judgment["relevance_score"], article["title"])
            else:
                logger.debug("Not relevant (%s): %s", judgment["relevance_score"], article["title"])

        if articles and errors == len(articles):
            logger.error("Every relevance judgment failed; check the LLM configuration")
        elif errors:
            logger.warning("%d/%d relevance judgments failed", errors, len(articles))

        logger.info("Filtered %d/%d articles", len(filtered), len(articles))

        return {
            "filtered_articles": filtered,
            "total_input": len(articles),
            "total_output": len(filtered),
            "judge_errors": errors,
        }

    def is_relevant(self, judgment: Dict[str, Any]) -> bool:
        """Apply the relevance decision rule."""
        return bool(judgment.get("relevant")) and judgment.get(
            "relevance_score", 0
        ) >= self.relevance_threshold

    def _build_prompt(self, article: Dict[str, Any]) -> str:
        return f"""You are an expert AI/ML news analyst. Judge if this article is relevant to AI/ML.
Article: Title: {article['title']} Summary: {article.get('summary', '')}

Relevant topics include: Machine Learning, LLMs, Neural Networks, Computer Vision, NLP, AI Research, AI Applications, Deep Learning, Transformers, GPT, Stable Diffusion, AI Ethics, AI Safety

Output ONLY valid JSON with this exact format: {{ "relevant": true or false, "relevance_score": 1-10, "reasoning": "brief explanation", "key_topics": ["topic1", "topic2"] }}

Examples: - "GPT-4 Released" -> {{"relevant": true, "relevance_score": 10, "reasoning": "Major LLM release", "key_topics": ["LLM", "GPT"]}} - "New JavaScript Framework" -> {{"relevant": false, "relevance_score": 1, "reasoning": "Web dev, not AI", "key_topics": []}}

Your JSON response:"""

    async def _judge_relevance(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use the LLM to judge article relevance.

        Never raises: failures become a "not relevant" judgment with
        ``error=True`` so one bad response cannot sink the whole batch.
        """
        try:
            response = await self._call_llm(self._build_prompt(article))
            return self._parse_judgment(response)
        except Exception as e:
            logger.warning("Could not judge %r: %s", article.get("title", "")[:60], e)
            return self._fallback_judgment(e)

    @staticmethod
    def _parse_judgment(response: str) -> Dict[str, Any]:
        """Parse and validate the model's JSON judgment.

        Accepts bare JSON, JSON in ``` fences, or JSON surrounded by prose.
        Raises ValueError when the response is unusable.
        """
        if not response or not response.strip():
            raise ValueError("empty response")

        json_text = response
        if "```json" in response:
            json_text = response.split("```json", 1)[1].split("```", 1)[0]
        elif "```" in response:
            json_text = response.split("```", 1)[1].split("```", 1)[0]
        else:
            match = _JSON_OBJECT.search(response)
            if match:
                json_text = match.group(0)

        try:
            data = json.loads(json_text.strip())
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}") from e

        if not isinstance(data, dict):
            raise ValueError("judgment is not a JSON object")

        missing = [k for k in ("relevant", "relevance_score", "reasoning") if k not in data]
        if missing:
            raise ValueError(f"missing keys: {', '.join(missing)}")

        try:
            score = int(round(float(data["relevance_score"])))
        except (TypeError, ValueError) as e:
            raise ValueError(f"relevance_score is not a number: {data['relevance_score']!r}") from e

        relevant = data["relevant"]
        if isinstance(relevant, str):
            relevant = relevant.strip().lower() == "true"

        topics = data.get("key_topics") or []
        if isinstance(topics, str):
            topics = [t.strip() for t in topics.split(",") if t.strip()]

        return {
            "relevant": bool(relevant),
            "relevance_score": max(0, min(10, score)),
            "reasoning": str(data["reasoning"]),
            "key_topics": [str(t) for t in topics],
        }

    @staticmethod
    def _fallback_judgment(error: BaseException) -> Dict[str, Any]:
        return {
            "relevant": False,
            "relevance_score": 0,
            "reasoning": f"Failed to judge: {error}",
            "key_topics": [],
            "error": True,
        }

    async def _save_result(self, result: Dict[str, Any], output_path: str):
        """Save filtered articles to markdown."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        articles = result["filtered_articles"]
        total_input = result["total_input"]
        total_output = result["total_output"]
        filter_rate = (total_output / total_input * 100) if total_input else 0.0

        with output.open("w", encoding="utf-8") as f:
            f.write("# Filtered AI/ML Articles\n\n")
            f.write(f"**Total Input:** {total_input}\n")
            f.write(f"**Total Output:** {total_output}\n")
            f.write(f"**Filter Rate:** {filter_rate:.1f}%\n")
            f.write(f"**Judge Errors:** {result.get('judge_errors', 0)}\n\n")
            f.write("---\n\n")

            for article in articles:
                f.write(f"## {article['title']}\n\n")
                f.write(f"**URL:** {article['url']}\n")
                f.write(f"**Relevance Score:** {article['relevance_score']}/10\n")
                f.write(f"**Reasoning:** {article['reasoning']}\n")
                f.write(f"**Key Topics:** {', '.join(article['key_topics'])}\n\n")
                f.write(f"{article['summary']}\n\n")
                f.write("---\n\n")

        logger.info("Saved %d filtered articles to %s", len(articles), output)
