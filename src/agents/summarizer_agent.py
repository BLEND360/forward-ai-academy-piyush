"""Agent that summarizes filtered articles."""

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agents.base_agent import BaseAgent
from src.skills.search_skill import SearchSkill

logger = logging.getLogger(__name__)


class SummarizerAgent(BaseAgent):
    """
    Summarizes filtered articles into a daily digest.

    Topics are summarized concurrently. When ``use_search_skill`` is on, each
    topic is enriched with related articles already stored in the database,
    found through the MCP-backed SearchSkill.
    """

    def __init__(
        self,
        search_skill: Optional[SearchSkill] = None,
        use_search_skill: bool = False,
        db_path: Optional[str] = None,
        **agent_kwargs: Any,
    ):
        super().__init__(**agent_kwargs)
        self.search_skill = search_skill or (SearchSkill(db_path=db_path) if use_search_skill else None)

    async def _load_context(self, input_path: str) -> Dict[str, Any]:
        """Load filtered articles."""
        content = Path(input_path).read_text(encoding="utf-8")
        articles = self._parse_markdown(content)
        logger.info("Loaded %d filtered articles from %s", len(articles), input_path)
        return {"articles": articles}

    def _parse_markdown(self, content: str) -> List[Dict]:
        """Parse filter output markdown to extract articles."""
        articles = []

        for section in content.split("---"):
            title_match = re.search(r"^## (.+)$", section, re.MULTILINE)
            if not title_match:
                continue

            score_match = re.search(r"\*\*Relevance Score:\*\* (\d+)", section)
            reason_match = re.search(r"\*\*Reasoning:\*\* (.+)", section)
            topics_match = re.search(r"\*\*Key Topics:\*\* (.*)", section)
            url_match = re.search(r"\*\*URL:\*\* (.+)", section)

            articles.append(
                {
                    "title": title_match.group(1).strip(),
                    "url": url_match.group(1).strip() if url_match else "",
                    "relevance": int(score_match.group(1)) if score_match else 0,
                    "reasoning": reason_match.group(1).strip() if reason_match else "",
                    "topics": topics_match.group(1).strip() if topics_match else "",
                }
            )

        return articles

    @staticmethod
    def _group_by_topic(articles: List[Dict]) -> Dict[str, List[Dict]]:
        """Group articles by their first key topic."""
        topics: Dict[str, List[Dict]] = {}
        for article in articles:
            first = article["topics"].split(",")[0].strip() if article["topics"] else ""
            topics.setdefault(first or "Other", []).append(article)
        return topics

    async def _process(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize each topic concurrently."""
        articles = context["articles"]
        topics = self._group_by_topic(articles)
        logger.info("Summarizing %d articles across %d topics", len(articles), len(topics))

        names = list(topics)
        results = await asyncio.gather(
            *(self._summarize_topic(name, topics[name]) for name in names),
            return_exceptions=True,
        )

        summaries: Dict[str, str] = {}
        failed_topics: List[str] = []
        for name, result in zip(names, results):
            if isinstance(result, BaseException):
                # Degrade to a plain list of headlines rather than losing the topic.
                logger.error("Summary for topic %r failed: %s", name, result)
                failed_topics.append(name)
                summaries[name] = "\n".join(f"- {a['title']}" for a in topics[name])
            else:
                summaries[name] = result

        return {
            "topics": topics,
            "summaries": summaries,
            "total_articles": len(articles),
            "failed_topics": failed_topics,
        }

    async def _related_context(self, topic: str) -> str:
        """Find related stored articles through the MCP SearchSkill."""
        if not self.search_skill or topic == "Other":
            return ""

        result = await self.search_skill.search(topic, limit=3)
        if not result.get("success") or not result.get("articles"):
            return ""

        titles = "\n".join(f"- {a.get('title', '')}" for a in result["articles"])
        return f"\n\nRelated articles already in our archive (for context only):\n{titles}"

    async def _summarize_topic(self, topic: str, articles: List[Dict]) -> str:
        """Generate summary for a topic."""
        articles_text = "\n".join(f"- {a['title']}: {a['reasoning']}" for a in articles)

        try:
            related = await self._related_context(topic)
        except Exception as e:  # enrichment is optional
            logger.warning("SearchSkill failed for %r: %s", topic, e)
            related = ""

        prompt = f"""Summarize these {topic} articles into 2-3 sentences for a daily digest:

{articles_text}{related}

Focus on main themes and key developments. Be concise and informative."""

        summary = await self._call_llm(prompt)
        return summary.strip()

    async def _save_result(self, result: Dict[str, Any], output_path: str):
        """Save summary."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# AI/ML Daily Digest - Summary\n\n")
            f.write(f"**Total Articles:** {result['total_articles']}\n\n")

            if not result["summaries"]:
                f.write("_No relevant articles today._\n")

            for topic, summary in result["summaries"].items():
                articles_count = len(result["topics"][topic])
                f.write(f"## {topic} ({articles_count} articles)\n\n")
                f.write(f"{summary}\n\n")
                f.write("---\n\n")

        logger.info("Saved summary to %s", output_path)
