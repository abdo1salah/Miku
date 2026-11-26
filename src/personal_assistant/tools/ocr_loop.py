"""Routing helper for the OCR loop."""

from typing import Literal

from personal_assistant.agent.state import MessagesState


def _pages(state: MessagesState):
    if state.ocr_pages is not None:
        return state.ocr_pages
    return state.pdf_pages


def should_loop_ocr(state: MessagesState) -> Literal["ocr", "model"]:
    pages = _pages(state)
    if pages is None:
        return "model"
    if state.current_page_idx < len(pages):
        return "ocr"
    return "model"
