"""Long-term memory tools backed by a local SQLite database."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from datetime import UTC, datetime

from langchain_core.tools import tool

from personal_assistant.config import MEMORY_DB_PATH, migrate_legacy_data

DB_PATH = MEMORY_DB_PATH

_FTS_AVAILABLE = True
_FTS_TRIGGERS = (
    """
    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, content, tags)
        VALUES (new.id, new.content, new.tags);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, content, tags)
        VALUES ('delete', old.id, old.content, old.tags);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, content, tags)
        VALUES ('delete', old.id, old.content, old.tags);
        INSERT INTO memories_fts(rowid, content, tags)
        VALUES (new.id, new.content, new.tags);
    END
    """,
)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    global _FTS_AVAILABLE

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
    conn.execute(
        "CREATE INDEX IF NOT EXISTS memories_created_at_idx ON memories(created_at)"
    )

    if not _FTS_AVAILABLE:
        return

    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                tags,
                content='memories',
                content_rowid='id'
            )
            """
        )
        for trigger in _FTS_TRIGGERS:
            conn.execute(trigger)

        memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        fts_count = conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
        if memory_count and not fts_count:
            conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')")
    except sqlite3.OperationalError:
        _FTS_AVAILABLE = False


def _connect() -> sqlite3.Connection:
    migrate_legacy_data()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    _ensure_schema(conn)
    return conn


@contextlib.contextmanager
def _connection():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _format_rows(rows: list[sqlite3.Row]) -> str:
    if not rows:
        return "No memories found."
    lines = []
    for row in rows:
        tag_str = f" [tags: {row['tags']}]" if row["tags"] else ""
        lines.append(
            f"#{row['id']}: {row['content']}{tag_str} (saved {row['created_at']})"
        )
    return "\n".join(lines)


def _fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_'-]+", query)
    return " OR ".join(f'"{token}"' for token in tokens)


def _search_like(conn: sqlite3.Connection, query: str) -> list[sqlite3.Row]:
    like = f"%{query}%"
    return conn.execute(
        """
        SELECT id, content, tags, created_at
        FROM memories
        WHERE content LIKE ? OR tags LIKE ?
        ORDER BY id DESC
        LIMIT 50
        """,
        (like, like),
    ).fetchall()


@tool
def save_memory(content: str, tags: str = "") -> str:
    """Saves a fact or preference to long-term memory for future sessions.

    Args:
        content: The fact or information to remember (e.g. "User's favorite fruit is mango").
        tags: Optional comma-separated tags for easier recall.
    """
    content = content.strip()
    if not content:
        return "Error: memory content cannot be empty."
    tags = tags.strip()
    now = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        with _connection() as conn:
            existing = conn.execute(
                "SELECT id FROM memories WHERE lower(content) = lower(?)",
                (content,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE memories SET updated_at = ? WHERE id = ?",
                    (now, existing["id"]),
                )
                return f"Memory already exists (#{existing['id']}): {content}"

            cur = conn.execute(
                "INSERT INTO memories (content, tags, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (content, tags, now, now),
            )
            return f"Saved memory #{cur.lastrowid}: {content}"
    except Exception as exc:
        return f"Error saving memory: {exc}"


@tool
def search_memory(query: str = "") -> str:
    """Searches long-term memory. Returns all memories if query is empty.

    Args:
        query: Keyword or phrase to search for in stored memories.
    """
    query = query.strip()
    try:
        with _connection() as conn:
            if not query:
                rows = conn.execute(
                    """
                    SELECT id, content, tags, created_at
                    FROM memories
                    ORDER BY id DESC
                    LIMIT 50
                    """
                ).fetchall()
            else:
                rows: list[sqlite3.Row] = []
                if _FTS_AVAILABLE:
                    match = _fts_query(query)
                    if match:
                        try:
                            rows = conn.execute(
                                """
                                SELECT m.id, m.content, m.tags, m.created_at
                                FROM memories_fts AS f
                                JOIN memories AS m ON m.id = f.rowid
                                WHERE memories_fts MATCH ?
                                ORDER BY rank
                                LIMIT 50
                                """,
                                (match,),
                            ).fetchall()
                        except sqlite3.OperationalError:
                            rows = []
                if not rows:
                    rows = _search_like(conn, query)
        return _format_rows(rows)
    except Exception as exc:
        return f"Error searching memory: {exc}"


@tool
def delete_memory(memory_id: int = 0, fact: str = "") -> str:
    """Deletes a memory by its id or by matching content.

    Args:
        memory_id: The numeric id of the memory to delete (from search_memory).
        fact: If id is 0, delete memories whose content contains this text.
    """
    fact = fact.strip()
    try:
        with _connection() as conn:
            if memory_id:
                cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                if cur.rowcount:
                    return f"Deleted memory #{memory_id}."
                return f"No memory found with id {memory_id}."
            if fact:
                like = f"%{fact}%"
                cur = conn.execute(
                    "DELETE FROM memories WHERE content LIKE ?", (like,)
                )
                return f"Deleted {cur.rowcount} memory/memories matching '{fact}'."
            return "Provide either memory_id or fact to delete."
    except Exception as exc:
        return f"Error deleting memory: {exc}"
