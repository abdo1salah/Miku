"""Unit tests for search retries without network access."""

from __future__ import annotations

import personal_assistant.tools.search_tool as search_tool
from personal_assistant.tools.search_tool import fetch_webpage, web_search


def _patch(monkeypatch, ddgs_class) -> None:
    monkeypatch.setattr(search_tool, "DDGS", ddgs_class)
    monkeypatch.setattr(search_tool.time, "sleep", lambda _seconds: None)


def test_web_search_retries_after_transient_failure(monkeypatch) -> None:
    class _FlakyDDGS:
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query, **kwargs):
            type(self).calls += 1
            if type(self).calls < 2:
                raise RuntimeError("temporary")
            return [{"title": "Title", "href": "https://example.com", "body": "Body"}]

    _patch(monkeypatch, _FlakyDDGS)

    result = web_search.invoke({"query": "test", "max_results": 1})

    assert "Title" in result
    assert _FlakyDDGS.calls == 2


def test_web_search_returns_error_after_all_attempts(monkeypatch) -> None:
    class _AlwaysFailDDGS:
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query, **kwargs):
            type(self).calls += 1
            raise RuntimeError("boom")

    _patch(monkeypatch, _AlwaysFailDDGS)

    result = web_search.invoke({"query": "test", "max_results": 1})

    assert "Error searching" in result
    assert _AlwaysFailDDGS.calls == search_tool._SEARCH_ATTEMPTS


def test_fetch_webpage_retries_after_transient_failure(monkeypatch) -> None:
    class _FlakyFetchDDGS:
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract(self, url):
            type(self).calls += 1
            if type(self).calls < 2:
                raise RuntimeError("temporary")
            return {"content": "Hello world"}

    _patch(monkeypatch, _FlakyFetchDDGS)

    result = fetch_webpage.invoke({"url": "https://example.com", "max_chars": 100})

    assert "Hello world" in result
    assert _FlakyFetchDDGS.calls == 2


def test_fetch_webpage_rejects_invalid_url() -> None:
    result = fetch_webpage.invoke({"url": "example.com"})

    assert result.startswith("Error: URL must start with http:// or https://")
