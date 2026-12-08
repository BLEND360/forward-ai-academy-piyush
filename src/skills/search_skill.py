"""Reusable search skill using MCP."""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger(__name__)


class SearchSkill:
    """
    Reusable skill for searching articles.

    Uses MCP database server to search.
    Demonstrates skill pattern: higher-level abstraction over tools.
    """

    def __init__(self, db_path: Optional[str] = None, timeout: float = 20.0):
        """
        Args:
            db_path: SQLite file the MCP server should read (default: data/news_agent.db).
            timeout: Seconds before a search is abandoned.
        """
        project_root = Path(__file__).resolve().parents[2]
        env = dict(os.environ)
        if db_path:
            env["NEWS_DB_PATH"] = str(Path(db_path).resolve())
        self.timeout = timeout
        self.server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.mcp.database_server"],
            cwd=str(project_root),
            env=env,
        )

    async def search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        """
        Search for articles.

        Args:
            query: Search query
            limit: Max results

        Returns:
            Dict with results and metadata
        """
        logger.info("SearchSkill: searching for %r", query)

        try:
            return await asyncio.wait_for(self._search(query, limit), timeout=self.timeout)
        except Exception as e:
            logger.warning("SearchSkill search for %r failed: %s", query, e)
            return {"success": False, "query": query, "error": str(e) or type(e).__name__, "articles": []}

    async def _search(self, query: str, limit: int) -> Dict[str, Any]:
        """Call the search_articles tool on the MCP database server."""
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                result = await session.call_tool("search_articles", {"query": query, "limit": limit})
                if getattr(result, "isError", False):
                    raise RuntimeError(result.content[0].text if result.content else "tool error")

                data = json.loads(result.content[0].text)
                logger.info("SearchSkill: %d matches for %r", data["total"], query)

                return {
                    "success": True,
                    "query": query,
                    "total": data["total"],
                    "articles": data["articles"],
                }



# Test it
async def test_search_skill():
    """Test search skill."""
    skill = SearchSkill()

    result = await skill.search("machine learning", limit=5)

    print(f"\n✅ SearchSkill tested")
    print(f"   Success: {result['success']}")
    if result["success"]:
        print(f"   Total: {result['total']}")
    else:
        print(f"   Error: {result['error']}")
    print(f"   Articles: {len(result['articles'])}")

    if result["articles"]:
        print(f"\n   First result:")
        print(f"   - {result['articles'][0]['title']}")


if __name__ == "__main__":
    asyncio.run(test_search_skill())
