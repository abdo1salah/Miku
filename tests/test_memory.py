"""Tests for the long-term memory SQLite store."""

from __future__ import annotations

import pytest

from personal_assistant.tools import memory_tool


@pytest.fixture
def memory_db(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_tool, "DB_PATH", tmp_path / "memory.db")
    return memory_tool


def test_save_and_list(memory_db) -> None:
    result = memory_db.save_memory.invoke(
        {"content": "Favorite fruit is mango", "tags": "food,preference"}
    )
    assert "Saved memory #" in result

    listing = memory_db.search_memory.invoke({"query": ""})
    assert "mango" in listing
    assert "food,preference" in listing


def test_duplicate_is_not_inserted_twice(memory_db) -> None:
    memory_db.save_memory.invoke({"content": "Likes tea", "tags": ""})
    second = memory_db.save_memory.invoke({"content": "Likes tea", "tags": ""})

    assert "already exists" in second
    listing = memory_db.search_memory.invoke({"query": ""})
    assert listing.count("Likes tea") == 1


def test_full_text_search(memory_db) -> None:
    memory_db.save_memory.invoke({"content": "Prefers dark mode", "tags": "ui"})
    memory_db.save_memory.invoke({"content": "Lives in Cairo", "tags": "location"})

    result = memory_db.search_memory.invoke({"query": "dark mode"})
    assert "dark mode" in result
    assert "Cairo" not in result


def test_delete_by_fact(memory_db) -> None:
    memory_db.save_memory.invoke({"content": "Temporary note", "tags": ""})

    result = memory_db.delete_memory.invoke({"memory_id": 0, "fact": "Temporary"})
    assert "Deleted 1" in result
    assert "No memories found." in memory_db.search_memory.invoke({"query": ""})


def test_empty_content_is_rejected(memory_db) -> None:
    result = memory_db.save_memory.invoke({"content": "   ", "tags": ""})
    assert "cannot be empty" in result
