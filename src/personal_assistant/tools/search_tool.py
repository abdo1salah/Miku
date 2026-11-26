"""Web search and full-page fetching tools powered by DuckDuckGo (ddgs)."""

from __future__ import annotations

import time

from ddgs import DDGS
from langchain_core.tools import tool

_SEARCH_TIMEOUT = 10
_SEARCH_ATTEMPTS = 3


def _backoff(attempt: int) -> None:
    if attempt < _SEARCH_ATTEMPTS - 1:
        time.sleep(1.0 * (attempt + 1))


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web for information.

    Args:
        query: The search query.
        max_results: Number of results to return (default: 5).
    """
    last_error = "No results found."
    for attempt in range(_SEARCH_ATTEMPTS):
        try:
            with DDGS(timeout=_SEARCH_TIMEOUT) as ddgs:
                results = ddgs.text(query, max_results=max_results)
            if results:
                lines = []
                for i, result in enumerate(results, 1):
                    lines.append(
                        f"{i}. {result['title']}\n"
                        f"URL: {result['href']}\n"
                        f"{result['body']}"
                    )
                return "\n\n".join(lines)
            last_error = "No results found."
        except Exception as exc:
            last_error = str(exc)
        _backoff(attempt)
    return f"Error searching for '{query}': {last_error}"


@tool
def fetch_webpage(url: str, max_chars: int = 8000) -> str:
    """Fetches and returns the full text content of a webpage.

    Args:
        url: The URL to fetch (http:// or https://).
        max_chars: Maximum characters to return to prevent overflow (default: 8000).
    """
    if not url.startswith(("http://", "https://")):
        return f"Error: URL must start with http:// or https://. Got '{url}'."

    last_error = "No content found."
    for attempt in range(_SEARCH_ATTEMPTS):
        try:
            with DDGS(timeout=_SEARCH_TIMEOUT) as ddgs:
                extracted = ddgs.extract(url)
            content = extracted.get("content", "")
            if content:
                if len(content) > max_chars:
                    content = content[:max_chars] + "\n...[truncated]"
                return f"--- Content of {url} ---\n{content}"
            last_error = "No content found."
        except Exception as exc:
            last_error = str(exc)
        _backoff(attempt)
    return f"Error fetching '{url}': {last_error}"
