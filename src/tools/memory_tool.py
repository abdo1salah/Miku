"""Long-term memory tools backed by a local SQLite database."""

import os
import sqlite3
from datetime import datetime
from pathlib import Path

from langchain_core.tools import tool
from personal_assistant.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "memory.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            tags TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


@tool
def save_memory(content: str, tags: str = "") -> str:
    """Saves a fact or preference to long-term memory for future sessions.

    Args:
        content: The fact or information to remember (e.g. "User's favorite fruit is mango").
        tags: Optional comma-separated tags for easier recall.
    """
    try:
        now = datetime.utcnow().isoformat()
        with _connect() as conn:
            cur = conn.execute(
                "INSERT INTO memories (content, tags, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (content.strip(), tags.strip(), now, now),
            )
            conn.commit()
            return f"Saved memory #{cur.lastrowid}: {content.strip()}"
    except Exception as e:
        return f"Error saving memory: {str(e)}"


@tool
def search_memory(query: str = "") -> str:
    """Searches long-term memory. Returns all memories if query is empty.

    Args:
        query: Keyword or phrase to search for in stored memories.
    """
    try:
        with _connect() as conn:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = conn.execute(
                    "SELECT id, content, tags, created_at FROM memories WHERE content LIKE ? OR tags LIKE ? ORDER BY id DESC",
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, content, tags, created_at FROM memories ORDER BY id DESC LIMIT 50"
                ).fetchall()
        if not rows:
            return "No memories found."
        lines = []
        for mid, content, tags, created in rows:
            tag_str = f" [tags: {tags}]" if tags else ""
            lines.append(f"#{mid}: {content}{tag_str} (saved {created})")
        return "\n".join(lines)
    except Exception as e:
        return f"Error searching memory: {str(e)}"


@tool
def delete_memory(memory_id: int = 0, fact: str = "") -> str:
    """Deletes a memory by its id or by matching content.

    Args:
        memory_id: The numeric id of the memory to delete (from search_memory).
        fact: If id is 0, delete memories whose content contains this text.
    """
    try:
        with _connect() as conn:
            if memory_id:
                cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                conn.commit()
                if cur.rowcount:
                    return f"Deleted memory #{memory_id}."
                return f"No memory found with id {memory_id}."
            if fact.strip():
                like = f"%{fact.strip()}%"
                cur = conn.execute("DELETE FROM memories WHERE content LIKE ?", (like,))
                conn.commit()
                return f"Deleted {cur.rowcount} memory/memories matching '{fact.strip()}'."
            return "Provide either memory_id or fact to delete."
    except Exception as e:
        return f"Error deleting memory: {str(e)}"
