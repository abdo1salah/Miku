"""OCR graph node: process document pages one at a time."""

from __future__ import annotations

import base64
import re
import shutil
from pathlib import Path

from langchain_core.messages import HumanMessage

from personal_assistant.agent.llm import get_ocr_model
from personal_assistant.agent.state import MessagesState

_SEPARATOR_RE = re.compile(r"^\s*[-_=*~]{3,}\s*$")
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_ocr_model()
    return _llm


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content or "")


def clean_ocr_text(text: str) -> str:
    """Remove common OCR artifacts such as repeated separator lines."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept = [line.rstrip() for line in lines if not _SEPARATOR_RE.match(line)]

    collapsed: list[str] = []
    blank_run = 0
    for line in kept:
        if line.strip():
            blank_run = 0
            collapsed.append(line)
        else:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
    return "\n".join(collapsed).strip()


def _current_pages(state: MessagesState) -> tuple[list[str] | None, bool]:
    if state.ocr_pages is not None:
        return state.ocr_pages, True
    if state.pdf_pages is not None:
        return state.pdf_pages, False
    return None, False


def _load_page(page: str, is_path: bool) -> tuple[str, Path | None]:
    if not is_path:
        return page, None
    path = Path(page)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return encoded, path


def _cleanup_temp_dir(temp_dir: str | None) -> None:
    if temp_dir:
        shutil.rmtree(temp_dir, ignore_errors=True)


def ocr_node(state: MessagesState):
    pages, pages_are_paths = _current_pages(state)
    if not pages:
        return {"ocr_pages": None, "pdf_pages": None, "current_page_idx": 0}

    index = state.current_page_idx
    page = pages[index]
    page_path: Path | None = None
    encoded: str | None = None
    try:
        encoded, page_path = _load_page(page, pages_are_paths)
    except Exception as exc:
        raw_text = f"[OCR error: could not read page: {exc}]"

    if encoded is not None:
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Extract all text from this page accurately.",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{encoded}"
                    },
                },
            ]
        )
        try:
            response = _get_llm().invoke([message])
            raw_text = _content_to_text(response.content)
        except Exception as exc:
            raw_text = f"[OCR error: {exc}]"

    if page_path is not None:
        try:
            page_path.unlink()
        except OSError:
            pass

    page_text = clean_ocr_text(raw_text) or "(No text detected.)"
    updated_results = (state.ocr_results or []) + [
        f"--- Page {index + 1} ---\n{page_text}"
    ]
    next_index = index + 1

    if next_index < len(pages):
        return {
            "current_page_idx": next_index,
            "ocr_results": updated_results,
        }

    full_ocr_text = "\n\n".join(updated_results)
    _cleanup_temp_dir(state.ocr_temp_dir)
    return {
        "ocr_pages": None,
        "ocr_temp_dir": None,
        "pdf_pages": None,
        "current_page_idx": 0,
        "ocr_results": None,
        "messages": [
            HumanMessage(
                content=f"OCR extracted text from document:\n\n{full_ocr_text}"
            )
        ],
    }
