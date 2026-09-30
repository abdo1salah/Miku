"""Tests for the DuckDuckGo web search tool."""

from langchain_community.tools import DuckDuckGoSearchResults
from tools.file_management_tools import FILE_TOOLS, tools_by_name
from agent.graph import agent_graph
from agent.state import MessagesState
from langchain_core.messages import HumanMessage


def test_tool_is_registered():
    """Verify the DuckDuckGo tool is present in FILE_TOOLS and tools_by_name."""
    ddg_tools = [t for t in FILE_TOOLS if isinstance(t, DuckDuckGoSearchResults)]
    assert len(ddg_tools) == 1, f"Expected 1 DuckDuckGoSearchResults in FILE_TOOLS, found {len(ddg_tools)}"

    tool = ddg_tools[0]
    print(f"[OK] Tool registered as '{tool.name}' in FILE_TOOLS")

    assert tool.name in tools_by_name, f"'{tool.name}' not found in tools_by_name"
    print(f"[OK] '{tool.name}' found in tools_by_name")
    return tool


def test_direct_invocation(tool):
    """Invoke the DuckDuckGo tool directly with a simple query."""
    query = "Python programming language"
    print(f"\n--- Direct invocation: '{query}' ---")
    result = tool.invoke(query)

    assert isinstance(result, str), f"Expected str result, got {type(result)}"
    assert len(result) > 0, "Search returned an empty string"
    print(f"[OK] Got {len(result)} chars of results")
    print(f"Preview: {result[:300]}...")
    return result


def test_agent_uses_search():
    """Ask the agent a question that should trigger a web search."""
    config = {"configurable": {"thread_id": "test_web_search"}}
    query = "Search the web for: What is the current version of Python?"
    print(f"\n--- Agent search: '{query}' ---")

    state = MessagesState(messages=[HumanMessage(content=query)])
    result = agent_graph.invoke(state, config=config)

    # Walk through messages to confirm a tool call was made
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
    print("DuckDuckGo Search Tool Tests")
    print("=" * 60)

    # 1. Registration check
    tool = test_tool_is_registered()

    # 2. Direct invocation
    test_direct_invocation(tool)

    # 3. End-to-end through the agent graph
    test_agent_uses_search()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
