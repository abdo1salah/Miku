from langchain_core.messages import SystemMessage

from personal_assistant.agent.llm import get_chat_model
from personal_assistant.agent.prompts import SYSTEM_PROMPT
from personal_assistant.agent.state import MessagesState
from personal_assistant.tools.file_management_tools import FILE_TOOLS

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_chat_model().bind_tools(FILE_TOOLS)
    return _llm


def model_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state.messages
    llm = _get_llm()
    response = llm.invoke(messages)

    # Check if the assistant asked a question or requested confirmation
    text = response.content if isinstance(response.content, str) else ""
    is_question = "?" in text or any(
        phrase in text.lower()
        for phrase in ["confirm", "would you like", "should i", "do you want", "are you sure"]
    )

    current_calls = getattr(state, "llm_calls", 0) if hasattr(state, "llm_calls") else state.get("llm_calls", 0)
    return {
        "messages": [response],
        "awaiting_reply": is_question,
        "llm_calls": current_calls + 1,
    }
