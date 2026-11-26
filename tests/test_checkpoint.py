"""Tests for conversation checkpoint helpers."""

from __future__ import annotations

import sqlite3
import uuid

from personal_assistant.agent import graph
from personal_assistant.config import CHECKPOINT_DB_PATH


def test_session_config_shape() -> None:
    assert graph.session_config("abc") == {"configurable": {"thread_id": "abc"}}


def test_list_and_clear_session() -> None:
    thread_id = f"pytest-{uuid.uuid4()}"
    conn = sqlite3.connect(str(CHECKPOINT_DB_PATH))
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id,
                    parent_checkpoint_id, type, checkpoint, metadata
                ) VALUES (?, '', ?, NULL, 'msgpack', ?, ?)
                """,
                (thread_id, str(uuid.uuid4()), b"", b"{}"),
            )
    finally:
        conn.close()

    sessions = graph.list_sessions()
    assert any(row["thread_id"] == thread_id for row in sessions)

    cleared = graph.clear_session(thread_id)
    assert cleared >= 1
    assert not any(row["thread_id"] == thread_id for row in graph.list_sessions())
