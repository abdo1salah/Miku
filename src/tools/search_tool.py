"""Web search and full-page fetching tools powered by DuckDuckGo (ddgs)."""

from ddgs import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web for information.

    Args:
        query: The search query.
        max_results: Number of results to return (default: 5).
    """
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_results)
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. {r['title']}\nURL: {r['href']}\n{r['body']}")
        return "\n\n".join(lines) if lines else "No results found."
    except Exception as e:
        return f"Error searching for '{query}': {str(e)}"


@tool
def fetch_webpage(url: str, max_chars: int = 8000) -> str:
    """Fetches and returns the full text content of a webpage.

    Args:
        url: The URL to fetch (http:// or https://).
        max_chars: Maximum characters to return to prevent overflow (default: 8000).
    """
    try:
        if not url.startswith(("http://", "https://")):
            return f"Error: URL must start with http:// or https://. Got '{url}'."
        with DDGS() as ddgs:
            extracted = ddgs.extract(url)
        content = extracted.get("content", "")
        if len(content) > max_chars:
            content = content[:max_chars] + "\n...[truncated]"
        return f"--- Content of {url} ---\n{content}"
    except Exception as e:
        return f"Error fetching '{url}': {str(e)}"
