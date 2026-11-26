"""Tool registry — single source of truth for all tools available to the agent."""

from personal_assistant.tools.file_management_tools import FILE_TOOLS, tools_by_name

ALL_TOOLS = FILE_TOOLS

__all__ = ["ALL_TOOLS", "FILE_TOOLS", "tools_by_name"]
