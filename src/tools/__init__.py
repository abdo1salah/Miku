"""Tool registry — single source of truth for all tools available to the agent."""

from tools.file_tools import list_directory, navigate_to_directory, read_file, write_file
from tools.pdf_tool import pdf_to_ocr
from tools.image_tool import image_to_ocr
from tools.search_tool import search

ALL_TOOLS = [
    list_directory,
    navigate_to_directory,
    read_file,
    write_file,
    pdf_to_ocr,
    image_to_ocr,
    search,
]

tools_by_name = {tool.name: tool for tool in ALL_TOOLS}
