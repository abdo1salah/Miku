"""Network tests for the web search and page fetch tools."""

from __future__ import annotations

import pytest

from personal_assistant.tools import ALL_TOOLS, tools_by_name

pytestmark = pytest.mark.integration


def test_tools_registered() -> None:
    names = {tool.name for tool in ALL_TOOLS}
    assert "web_search" in names
    assert "fetch_webpage" in names
    assert "web_search" in tools_by_name
    assert "fetch_webpage" in tools_by_name


def test_web_search_direct() -> None:
    tool = tools_by_name["web_search"]
    result = tool.invoke({"query": "Python programming language", "max_results": 3})
    assert isinstance(result, str)
    assert result


def test_fetch_webpage_direct() -> None:
    tool = tools_by_name["fetch_webpage"]
    result = tool.invoke({"url": "https://example.com", "max_chars": 500})
    assert isinstance(result, str)
    assert result
