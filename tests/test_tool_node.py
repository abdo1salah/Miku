"""Tool-node error handling tests."""

from __future__ import annotations

from langchain_core.messages import AIMessage

import personal_assistant.tools.tool_node as tool_node_module
from personal_assistant.agent.state import MessagesState
from personal_assistant.tools.tool_node import tool_node


def _call(name: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": call_id}],
    )


def test_unknown_tool_returns_error_instead_of_crashing() -> None:
    result = tool_node(MessagesState(messages=[_call("...", "call_1")]))

    assert len(result["messages"]) == 1
    assert "unknown tool '...'" in result["messages"][0].content


def test_tool_exception_returns_error(monkeypatch) -> None:
    class _Boom:
        def invoke(self, args):
            raise RuntimeError("boom")

    monkeypatch.setitem(tool_node_module.tools_by_name, "boom", _Boom())

    result = tool_node(MessagesState(messages=[_call("boom", "call_2")]))

    assert len(result["messages"]) == 1
    assert "Error running boom: boom" in result["messages"][0].content
