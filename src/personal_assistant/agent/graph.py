"""LangGraph agent graph with a durable SQLite checkpointer."""

from __future__ import annotations

import sqlite3
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from personal_assistant.agent.model_node import model_node
from personal_assistant.agent.state import MessagesState
from personal_assistant.config import CHECKPOINT_DB_PATH, migrate_legacy_data
from personal_assistant.tools.ocr_loop import should_loop_ocr
from personal_assistant.tools.ocr_node import ocr_node
from personal_assistant.tools.tool_node import should_continue, tool_node

agent_builder = StateGraph(MessagesState)

agent_builder.add_node("model", model_node)
agent_builder.add_node("tools", tool_node)
agent_builder.add_node("ocr", ocr_node)

agent_builder.add_edge(START, "model")
agent_builder.add_conditional_edges("model", should_continue, ["tools", END])
agent_builder.add_conditional_edges("ocr", should_loop_ocr, ["ocr", "model"])
agent_builder.add_conditional_edges("tools", should_loop_ocr, ["ocr", "model"])

migrate_legacy_data()
CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_conn = sqlite3.connect(
    str(CHECKPOINT_DB_PATH),
    check_same_thread=False,
    timeout=10.0,
)
_conn.execute("PRAGMA journal_mode=WAL")
_conn.execute("PRAGMA synchronous=NORMAL")
_conn.execute("PRAGMA busy_timeout=5000")

checkpointer = SqliteSaver(_conn)
checkpointer.setup()
agent_graph = agent_builder.compile(checkpointer=checkpointer)


def session_config(thread_id: str = "miku_text_session") -> dict[str, Any]:
    """Build a LangGraph config for a conversation thread."""
    return {"configurable": {"thread_id": thread_id}}


def _session_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(CHECKPOINT_DB_PATH), timeout=10.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def list_sessions() -> list[dict[str, Any]]:
    """Return saved conversation threads, newest first."""
    conn = _session_connection()
    try:
        rows = conn.execute(
            """
            SELECT thread_id,
                   COUNT(*) AS checkpoints,
                   MAX(checkpoint_id) AS latest_checkpoint
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY latest_checkpoint DESC
            """
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    return [
        {
            "thread_id": row[0],
            "checkpoints": row[1],
            "latest_checkpoint": row[2],
        }
        for row in rows
    ]


def clear_session(thread_id: str) -> int:
    """Delete all checkpoints and pending writes for a thread."""
    conn = _session_connection()
    try:
        with conn:
            writes = conn.execute(
                "DELETE FROM writes WHERE thread_id = ?", (thread_id,)
            ).rowcount
            checkpoints = conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            ).rowcount
    finally:
        conn.close()
    return checkpoints + writes


def clear_all_sessions() -> int:
    """Delete every saved conversation checkpoint."""
    conn = _session_connection()
    try:
        with conn:
            writes = conn.execute("DELETE FROM writes").rowcount
            checkpoints = conn.execute("DELETE FROM checkpoints").rowcount
    finally:
        conn.close()
    return checkpoints + writes
