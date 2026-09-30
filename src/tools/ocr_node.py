from langchain_core.messages import HumanMessage
from agent.state import MessagesState
from agent.llm import get_ocr_model

llm = get_ocr_model()

def ocr_node(state: MessagesState):
    if not state.pdf_pages:
        return {"pdf_pages": None, "current_page_idx": 0}

    # 1. OCR the current single page
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Extract all text from this page accurately."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{state.pdf_pages[state.current_page_idx]}"},
            },
        ]
    )
    response = llm.invoke([message])
    
    # 2. Accumulate extracted text
    page_text = f"--- Page {state.current_page_idx + 1} ---\n{response.content}"
    updated_results = (state.ocr_results or []) + [page_text]
    next_idx = state.current_page_idx + 1

    # 3. If more pages remain, loop without bloating `messages`
    if next_idx < len(state.pdf_pages):
        return {
            "current_page_idx": next_idx,
            "ocr_results": updated_results,
        }

    # 4. Final page complete: clean up huge images from memory and deliver combined text to messages
    full_ocr_text = "\n\n".join(updated_results)
    return {
        "pdf_pages": None,
        "current_page_idx": 0,
        "ocr_results": None,
        "messages": [HumanMessage(content=f"OCR extracted text from PDF:\n\n{full_ocr_text}")],
    }
