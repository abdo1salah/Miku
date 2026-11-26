"""Tool registry — single source of truth for all tools available to the agent."""

from personal_assistant.tools.file_tools import (
    list_directory,
    navigate_to_directory,
    read_file,
    write_file,
)
from personal_assistant.tools.image_tool import image_to_ocr
from personal_assistant.tools.memory_tool import delete_memory, save_memory, search_memory
from personal_assistant.tools.pdf_tool import pdf_to_ocr
from personal_assistant.tools.search_tool import fetch_webpage, web_search

FILE_TOOLS = [
    list_directory,
    navigate_to_directory,
    read_file,
    write_file,
    pdf_to_ocr,
    image_to_ocr,
    web_search,
    fetch_webpage,
    save_memory,
    search_memory,
    delete_memory,
]

tools_by_name = {tool.name: tool for tool in FILE_TOOLS}

# Backwards-compatible alias
ALL_TOOLS = FILE_TOOLS
