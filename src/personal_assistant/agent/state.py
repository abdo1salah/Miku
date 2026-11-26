"""Shared LangGraph state for the assistant."""

from __future__ import annotations

import operator
from typing import Annotated

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field


class MessagesState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add] = Field(default_factory=list)
    llm_calls: int = 0
    awaiting_reply: bool = False
    ocr_pages: list[str] | None = None
    ocr_temp_dir: str | None = None
    pdf_pages: list[str] | None = None
    current_page_idx: int = 0
    ocr_results: list[str] | None = None
