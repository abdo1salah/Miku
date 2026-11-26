"""Turn model output into plain prose suitable for text-to-speech."""

from __future__ import annotations

import re
import unicodedata

_EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x1F1E6, 0x1F1FF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0x2300, 0x23FF),
    (0x25A0, 0x25FF),
    (0x2900, 0x297F),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x3297, 0x3297),
    (0x3299, 0x3299),
    (0x1F3FB, 0x1F3FF),
)

_INVISIBLE = {"\ufe0e", "\ufe0f", "\u200d", "\u20e3"}


def _is_emoji(char: str) -> bool:
    codepoint = ord(char)
    if char in _INVISIBLE:
        return True
    if 0xE0020 <= codepoint <= 0xE007F:
        return True
    if any(start <= codepoint <= end for start, end in _EMOJI_RANGES):
        return True
    return unicodedata.category(char) == "So"


def clean_for_speech(text: str | None) -> str:
    """Remove markdown, symbols, emoji, and other TTS-hostile formatting."""
    if not text:
        return ""
    if not isinstance(text, str):
        text = str(text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Code blocks and inline code.
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)

    # Images, links, and raw URLs.
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<https?://[^>]+>", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text, flags=re.IGNORECASE)

    # HTML and emphasis.
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)

    # Headings and hashtags, but keep things like C#.
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    text = re.sub(r"(?<!\w)#\w+", "", text)

    # Speak common units instead of reading symbols.
    text = re.sub(r"°\s*C(?![A-Za-z])", " degrees Celsius", text, flags=re.IGNORECASE)
    text = re.sub(r"°\s*F(?![A-Za-z])", " degrees Fahrenheit", text, flags=re.IGNORECASE)
    text = text.replace("℃", " degrees Celsius").replace("℉", " degrees Fahrenheit")
    text = text.replace("°", " degrees ")
    text = text.replace("%", " percent ")

    # Remove emoji, pictographs, and other symbol characters.
    text = "".join(char for char in text if not _is_emoji(char))

    # Remaining markdown punctuation and bullet characters.
    text = text.replace("*", "").replace("`", "").replace("|", " ")
    for bullet in ("•", "‣", "◦", "▪", "·"):
        text = text.replace(bullet, " ")

    lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line or re.fullmatch(r"[-_=~:\s]{3,}", line):
            continue
        line = re.sub(r"^>\s?", "", line)
        line = re.sub(r"^\s*[-+•]\s+", "", line)
        line = re.sub(r"^\s*\d+[.)]\s+", "", line)
        line = line.strip()
        if not line:
            continue
        if not re.search(r"[.!?:;]$", line):
            line += "."
        lines.append(line)

    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text


def shorten_for_speech(
    text: str | None,
    max_sentences: int = 2,
    max_chars: int = 240,
) -> str:
    """Clean text and keep only the most useful opening sentences for TTS."""
    cleaned = clean_for_speech(text)
    if not cleaned:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    selected: list[str] = []
    total = 0
    for sentence in sentences:
        if len(selected) >= max_sentences:
            break
        if selected and total + len(sentence) + 1 > max_chars:
            break
        selected.append(sentence)
        total += len(sentence) + 1

    return " ".join(selected).strip() or cleaned
