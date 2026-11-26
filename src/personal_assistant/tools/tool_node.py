"""Tool execution node and model/tool routing helpers."""

from __future__ import annotations

import base64
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from langchain.messages import ToolMessage
from langgraph.graph import END

from personal_assistant.agent.state import MessagesState
from personal_assistant.tools.file_management_tools import tools_by_name


def _persist_pages(pages: list[str]) -> tuple[list[str], str]:
    """Write base64 pages to a temporary directory to keep checkpoints small."""
    temp_dir = tempfile.mkdtemp(prefix="miku-ocr-")
    paths: list[str] = []
    try:
        for index, encoded in enumerate(pages):
            path = Path(temp_dir) / f"page_{index:03d}.png"
            path.write_bytes(base64.b64decode(encoded))
            paths.append(str(path))
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return paths, temp_dir


def tool_node(state: MessagesState):
    """Perform the tool calls requested by the last assistant message."""
    messages = state.messages if hasattr(state, "messages") else state["messages"]
    result = []
    for tool_call in messages[-1].tool_calls:
        name = tool_call.get("name", "")
        call_id = tool_call.get("id", "")
        tool = tools_by_name.get(name)
        if tool is None:
            result.append(
                ToolMessage(
                    content=(
                        f"Error: unknown tool '{name}'. "
                        f"Available tools: {', '.join(sorted(tools_by_name))}."
                    ),
                    tool_call_id=call_id,
                )
            )
            continue
        try:
            observation = tool.invoke(tool_call.get("args", {}))
        except Exception as exc:
            result.append(
                ToolMessage(
                    content=f"Error running {name}: {exc}",
                    tool_call_id=call_id,
                )
            )
            continue
        if name in ("pdf_to_ocr", "image_to_ocr") and isinstance(
            observation, list
        ):
            try:
                paths, temp_dir = _persist_pages(observation)
            except Exception as exc:
                result.append(
                    ToolMessage(
                        content=f"Error preparing pages for OCR: {exc}",
                        tool_call_id=call_id,
                    )
                )
                return {"messages": result}
            result.append(
                ToolMessage(
                    content=f"Loaded {len(paths)} page(s) for OCR.",
                    tool_call_id=call_id,
                )
            )
            return {
                "ocr_pages": paths,
                "ocr_temp_dir": temp_dir,
                "pdf_pages": None,
                "current_page_idx": 0,
                "ocr_results": [],
                "messages": result,
            }
        result.append(
            ToolMessage(content=str(observation), tool_call_id=call_id)
        )
    return {"messages": result}


MAX_TOOL_ITERATIONS = 10


def should_continue(state: MessagesState) -> Literal["tools", END]:
    """Decide whether to run tools or stop based on the last assistant message."""
    messages = state.messages if hasattr(state, "messages") else state["messages"]
    last_message = messages[-1]
    llm_calls = (
        state.llm_calls
        if hasattr(state, "llm_calls")
        else state.get("llm_calls", 0)
    )

    if llm_calls >= MAX_TOOL_ITERATIONS:
        return END

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return END
