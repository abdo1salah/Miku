"""Tool registry — single source of truth for all tools available to the agent."""

from tools.file_tools import list_directory, navigate_to_directory, read_file, write_file
from tools.pdf_tool import pdf_to_ocr
from tools.image_tool import image_to_ocr
from tools.search_tool import web_search, fetch_webpage
from tools.memory_tool import save_memory, search_memory, delete_memory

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
