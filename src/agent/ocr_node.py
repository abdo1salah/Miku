"""OCR graph node and looping logic for page-by-page PDF processing."""

from langchain_core.messages import HumanMessage
from agent.state import MessagesState
from agent.llm import get_ocr_model
from typing import Literal

llm = get_ocr_model()


def ocr_node(state: MessagesState):
    # Pick current source: prefer pdf_pages, fall back to image_bytes
    is_pdf = state.pdf_pages is not None
    current_source = state.pdf_pages if is_pdf else state.image_bytes

    if not current_source:
        return {"pdf_pages": None, "image_bytes": None, "pdf_idx": 0, "image_idx": 0}

    # Use separate indices for each source
    idx = state.pdf_idx if is_pdf else state.image_idx
    label = "PDF" if is_pdf else "image"

    # 1. OCR the current image
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Describe this image in detail, including any text visible, objects present, and contextual information."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{current_source[idx]}"},
            },
        ]
    )
    response = llm.invoke([message])
    
    # 2. Accumulate extracted text
    page_text = f"--- {label} {idx + 1} ---\n{response.content}"
    updated_results = (state.ocr_results or []) + [page_text]

    # 3. Update the correct index
    updated_pdf_idx = state.pdf_idx + 1 if is_pdf else state.pdf_idx
    updated_image_idx = state.image_idx + 1 if not is_pdf else state.image_idx

    # 4. Check if current source is exhausted
    source_exhausted = idx + 1 >= len(current_source)

    # 5. If current source done but other source still has items, switch
    if source_exhausted:
        if is_pdf and state.image_bytes is not None and state.image_idx < len(state.image_bytes):
            # Switch to image processing
            return {
                "pdf_idx": updated_pdf_idx,
                "image_idx": state.image_idx,
                "ocr_results": updated_results,
            }
        elif not is_pdf and state.pdf_pages is not None and state.pdf_idx < len(state.pdf_pages):
            # Switch to PDF processing
            return {
                "pdf_idx": state.pdf_idx,
                "image_idx": updated_image_idx,
                "ocr_results": updated_results,
            }

    # 6. More items in current source, continue looping
    if not source_exhausted:
        return {
            "pdf_idx": updated_pdf_idx,
            "image_idx": updated_image_idx,
            "ocr_results": updated_results,
        }

    # 7. Both sources exhausted: clean up and deliver combined text
    full_ocr_text = "\n\n".join(updated_results)
    return {
        "pdf_pages": None,
        "image_bytes": None,
        "pdf_idx": 0,
        "image_idx": 0,
        "ocr_results": None,
        "messages": [HumanMessage(content=f"OCR extracted text:\n\n{full_ocr_text}")],
    }


def should_loop_ocr(state: MessagesState) -> Literal["ocr", "model"]:
    # Route to OCR if either source has unprocessed items
    pdf_active = state.pdf_pages is not None and state.pdf_idx < len(state.pdf_pages)
    images_active = state.image_bytes is not None and state.image_idx < len(state.image_bytes)
    if pdf_active or images_active:
        return "ocr"
    return "model"
