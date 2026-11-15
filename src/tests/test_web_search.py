"""Tests for the web search and full-page fetch tools."""

from tools import ALL_TOOLS, tools_by_name
from agent.graph import agent_graph
from agent.state import MessagesState
from langchain_core.messages import HumanMessage


def test_tools_registered():
    """Verify web_search and fetch_webpage are present in ALL_TOOLS and tools_by_name."""
    names = {t.name for t in ALL_TOOLS}
    assert "web_search" in names, "web_search not registered"
    assert "fetch_webpage" in names, "fetch_webpage not registered"
    assert "web_search" in tools_by_name
    assert "fetch_webpage" in tools_by_name
    print("[OK] web_search and fetch_webpage registered")


def test_web_search_direct():
    """Invoke web_search directly with a simple query."""
    tool = tools_by_name["web_search"]
    query = "Python programming language"
    print(f"\n--- Direct invocation: '{query}' ---")
    result = tool.invoke({"query": query, "max_results": 3})
    assert isinstance(result, str)
    assert len(result) > 0
    print(f"[OK] Got {len(result)} chars of results")
    print(f"Preview: {result[:300]}...")


def test_fetch_webpage_direct():
    """Invoke fetch_webpage directly on a simple page."""
    tool = tools_by_name["fetch_webpage"]
    url = "https://example.com"
    print(f"\n--- Fetch: '{url}' ---")
    result = tool.invoke({"url": url, "max_chars": 500})
    assert isinstance(result, str)
    assert len(result) > 0
    print(f"[OK] Got {len(result)} chars")
    print(f"Preview: {result[:200]}...")


def test_agent_uses_search():
    """Ask the agent a question that should trigger a web search."""
    config = {"configurable": {"thread_id": "test_web_search"}}
    query = "Search the web for: What is the current version of Python?"
    print(f"\n--- Agent search: '{query}' ---")

    state = MessagesState(messages=[HumanMessage(content=query)])
    result = agent_graph.invoke(state, config=config)

    tool_calls_made = [
        msg for msg in result["messages"]
        if getattr(msg, "tool_calls", None)
    ]
    tool_messages = [
        msg for msg in result["messages"]
        if msg.type == "tool"
    ]

    print(f"[INFO] Total messages: {len(result['messages'])}")
    print(f"[INFO] Messages with tool_calls: {len(tool_calls_made)}")
    print(f"[INFO] ToolMessages returned: {len(tool_messages)}")
    print(f"[OK] Agent response: {result['messages'][-1].content[:500]}")


if __name__ == "__main__":
    print("=" * 60)
    print("Web Search & Fetch Tests")
    print("=" * 60)

    test_tools_registered()
    test_web_search_direct()
    test_fetch_webpage_direct()
    test_agent_uses_search()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
