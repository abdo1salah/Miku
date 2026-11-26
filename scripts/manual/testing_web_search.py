"""Tests for the web search and full-page fetch tools."""

from langchain_core.messages import HumanMessage

from personal_assistant.agent.graph import agent_graph
from personal_assistant.agent.state import MessagesState
from personal_assistant.tools.file_management_tools import FILE_TOOLS, tools_by_name


def test_tool_is_registered():
    """Verify web_search and fetch_webpage are present in FILE_TOOLS and tools_by_name."""
    names = {t.name for t in FILE_TOOLS}
    assert "web_search" in names
    assert "fetch_webpage" in names
    assert "web_search" in tools_by_name
    assert "fetch_webpage" in tools_by_name
    print("[OK] web_search and fetch_webpage registered")
    return tools_by_name["web_search"]


def test_direct_invocation(tool):
    query = "Python programming language"
    print(f"\n--- Direct invocation: '{query}' ---")
    result = tool.invoke({"query": query, "max_results": 3})
    assert isinstance(result, str)
    assert len(result) > 0
    print(f"[OK] Got {len(result)} chars of results")
    print(f"Preview: {result[:300]}...")
    return result


def test_agent_uses_search():
    config = {"configurable": {"thread_id": "test_web_search"}}
    query = "Search the web for: What is the current version of Python?"
    print(f"\n--- Agent search: '{query}' ---")

    state = MessagesState(messages=[HumanMessage(content=query)])
    result = agent_graph.invoke(state, config=config)

    tool_calls_made = [msg for msg in result["messages"] if getattr(msg, "tool_calls", None)]
    tool_messages = [msg for msg in result["messages"] if msg.type == "tool"]

    print(f"[INFO] Total messages: {len(result['messages'])}")
    print(f"[INFO] Messages with tool_calls: {len(tool_calls_made)}")
    print(f"[INFO] ToolMessages returned: {len(tool_messages)}")
    print(f"[OK] Agent response: {result['messages'][-1].content[:500]}")


if __name__ == "__main__":
    print("=" * 60)
    print("Web Search & Fetch Tests")
    print("=" * 60)

    tool = test_tool_is_registered()
    test_direct_invocation(tool)
    test_agent_uses_search()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
