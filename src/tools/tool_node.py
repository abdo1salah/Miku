from langchain.messages import ToolMessage
from agent.state import MessagesState
from tools.file_management_tools import tools_by_name
from typing import Literal
from langgraph.graph import END


def tool_node(state: MessagesState):
    """Performs the tool call"""
    messages = state.messages if hasattr(state, "messages") else state["messages"]
    result = []
    for tool_call in messages[-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        if tool_call["name"] in ("pdf_to_ocr", "image_to_ocr") and isinstance(observation, list):
            result.append(ToolMessage(content=f"Loaded {len(observation)} page(s) for OCR.", tool_call_id=tool_call["id"]))
            return {"pdf_pages": observation, "current_page_idx": 0, "ocr_results": [], "messages": result}
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}


MAX_TOOL_ITERATIONS = 10

def should_continue(state: MessagesState) -> Literal["tools", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""
    messages = state.messages if hasattr(state, "messages") else state["messages"]
    last_message = messages[-1]
    llm_calls = state.llm_calls if hasattr(state, "llm_calls") else state.get("llm_calls", 0)

    if llm_calls >= MAX_TOOL_ITERATIONS:
        return END

    # If the LLM makes a tool call, then perform an action
    if getattr(last_message, "tool_calls", None):
        return "tools"

    # Otherwise, we stop (reply to the user)
    return END