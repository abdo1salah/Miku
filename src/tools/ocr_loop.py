from agent.state import MessagesState
from typing import Literal

def should_loop_ocr(state:MessagesState) -> Literal["ocr", "model"]:
    if state.pdf_pages is None:
        return "model"
    if state.current_page_idx < len(state.pdf_pages):
        return "ocr"
    else:
        return "model"    