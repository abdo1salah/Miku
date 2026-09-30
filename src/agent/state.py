from pydantic import BaseModel, Field
from typing import Annotated
import operator
from langchain_core.messages import AnyMessage

class MessagesState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add] = Field(default_factory=list)
    llm_calls: int = 0
    awaiting_reply: bool = False
    pdf_pages : list | None = None
    current_page_idx : int = 0
    ocr_results : list | None = None