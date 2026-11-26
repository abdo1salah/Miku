"""Tests for cleaning model output before text-to-speech."""

from __future__ import annotations

from personal_assistant.speech_text import clean_for_speech, shorten_for_speech


def test_removes_markdown_emphasis_emoji_and_bullets() -> None:
    raw = "**Average highs**: Around 25°C (77°F) 😊\n- **Rainfall**: Very little"

    cleaned = clean_for_speech(raw)

    assert "*" not in cleaned
    assert "😊" not in cleaned
    assert "Average highs: Around 25 degrees Celsius (77 degrees Fahrenheit)." in cleaned
    assert "Rainfall: Very little." in cleaned


def test_removes_links_code_and_html() -> None:
    raw = "See [the docs](https://example.com) and `code`.<br>"

    cleaned = clean_for_speech(raw)

    assert "https://" not in cleaned
    assert "`" not in cleaned
    assert "<br>" not in cleaned
    assert "See the docs and code." == cleaned


def test_preserves_tilde_paths() -> None:
    cleaned = clean_for_speech("Open ~/Downloads and ~/Documents.")

    assert "~/Downloads" in cleaned
    assert "~/Documents" in cleaned


def test_removes_list_markers_and_blockquotes() -> None:
    raw = "- First item\n2. Second item\n> Quote"

    cleaned = clean_for_speech(raw)

    assert cleaned == "First item. Second item. Quote."


def test_removes_table_separators() -> None:
    raw = "| Name | Value |\n| --- | --- |\n| Temp | 25°C |"

    cleaned = clean_for_speech(raw)

    assert "---" not in cleaned
    assert "|" not in cleaned
    assert "Temp" in cleaned
    assert "25 degrees Celsius" in cleaned


def test_removes_emoji_only_response() -> None:
    assert clean_for_speech("😊✨🎤") == ""


def test_speaks_percent() -> None:
    cleaned = clean_for_speech("Humidity is 50%.")

    assert "50 percent" in cleaned


def test_shorten_for_speech_keeps_opening_sentences() -> None:
    raw = "One. Two. Three. Four. Five."

    result = shorten_for_speech(raw, max_sentences=2)

    assert result == "One. Two."


def test_shorten_for_speech_defaults_to_two_sentences() -> None:
    assert shorten_for_speech("One. Two. Three. Four.") == "One. Two."


def test_shorten_for_speech_respects_character_limit() -> None:
    raw = "First sentence is short. Second sentence is quite a bit longer."

    result = shorten_for_speech(raw, max_sentences=5, max_chars=25)

    assert result == "First sentence is short."


def test_shorten_for_speech_cleans_markdown_and_emoji() -> None:
    raw = "**Cairo** is 18°C 😊. It feels like 17°C. More details follow."

    result = shorten_for_speech(raw, max_sentences=2)

    assert result == "Cairo is 18 degrees Celsius. It feels like 17 degrees Celsius."


def test_shorten_for_speech_handles_empty_text() -> None:
    assert shorten_for_speech("") == ""
    assert shorten_for_speech(None) == ""
