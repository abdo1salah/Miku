import os
from pathlib import Path
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults
from tools.pdf_tool import pdf_to_ocr
from tools.image_tool import image_to_ocr

def _resolve_path(path_str: str) -> Path:
    """Expands user tilde and resolves path against the current working directory."""
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    return path


@tool
def list_directory(path: str = ".") -> str:
    """Lists files and subdirectories in a directory.
    
    Args:
        path: Path to list (e.g. '.', '~/Documents', or 'subfolder'). Defaults to current directory.
    """
    try:
        target = _resolve_path(path)
        if not target.exists():
            return f"Error: Directory '{path}' does not exist (resolved: {target})."
        if not target.is_dir():
            return f"Error: '{path}' is a file, not a directory."

        entries = list(target.iterdir())
        if not entries:
            return f"Directory '{target}' is empty."

        # Separate and sort directories and files
        dirs = sorted([e.name for e in entries if e.is_dir()])
        files = sorted([e for e in entries if e.is_file()], key=lambda e: e.name)

        lines = [f"Contents of {target} (Current directory: {Path.cwd()}):"]
        
        # Display dirs
        for d in dirs[:30]:
            lines.append(f"  [DIR]  {d}/")

        # Display files with size
        for f in files[:30]:
            try:
                size_kb = f.stat().st_size / 1024
                size_str = f"{size_kb:.1f} KB" if size_kb >= 1 else f"{f.stat().st_size} B"
            except OSError:
                size_str = "unknown size"
            lines.append(f"  [FILE] {f.name} ({size_str})")

        total_items = len(dirs) + len(files)
        displayed_items = min(len(dirs), 30) + min(len(files), 30)
        if total_items > displayed_items:
            lines.append(f"... and {total_items - displayed_items} more items.")

        return "\n".join(lines)
    except PermissionError:
        return f"Error: Permission denied accessing '{path}'."
    except Exception as e:
        return f"Error listing directory '{path}': {str(e)}"


@tool
def navigate_to_directory(path: str) -> str:
    """Changes the current working directory for subsequent file operations.
    
    Args:
        path: Directory path to switch to (e.g. '~/Projects', '..', 'src').
    """
    try:
        target = _resolve_path(path)
        if not target.exists():
            return f"Error: Cannot navigate to '{path}'. Directory does not exist."
        if not target.is_dir():
            return f"Error: '{path}' is a file, not a directory."

        os.chdir(target)
        return f"Current working directory changed to: {Path.cwd()}"
    except PermissionError:
        return f"Error: Permission denied navigating to '{path}'."
    except Exception as e:
        return f"Error navigating to '{path}': {str(e)}"


@tool
def read_file(file_path: str, max_chars: int = 4000) -> str:
    """Reads and returns the text content of a file.
    
    Args:
        file_path: Relative or absolute path to the file to read.
        max_chars: Maximum characters to read to prevent prompt overflow (default: 4000).
    """
    try:
        target = _resolve_path(file_path)
        if not target.exists():
            return f"Error: File '{file_path}' does not exist (resolved: {target})."
        if not target.is_file():
            return f"Error: '{file_path}' is a directory, not a file."
        if target.suffix.lower() == ".pdf":
            return f"Error: '{target.name}' is a PDF file and cannot be read with read_file. You MUST use the 'pdf_to_ocr' tool to read and OCR PDF files."

        # Read text with replacement for non-UTF8 characters
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_chars + 1)

        if len(content) > max_chars:
            total_size = target.stat().st_size
            return (
                f"--- Start of {target.name} (showing first {max_chars} chars of {total_size} bytes) ---\n"
                f"{content[:max_chars]}\n"
                f"--- [Truncated] ---"
            )

        return f"--- Content of {target.name} ---\n{content}"
    except PermissionError:
        return f"Error: Permission denied reading '{file_path}'."
    except Exception as e:
        return f"Error reading file '{file_path}': {str(e)}"


@tool
def write_file(file_path: str, content: str, mode: str = "w") -> str:
    """Writes text content to a file. Creates parent directories if they don't exist.
    
    Args:
        file_path: Path of the file to write to.
        content: Text content to write into the file.
        mode: 'w' to overwrite existing file, or 'a' to append (default: 'w').
    """
    try:
        if mode not in ("w", "a"):
            return "Error: mode must be either 'w' (overwrite) or 'a' (append)."

        target = _resolve_path(file_path)
        # Ensure parent directories exist
        target.parent.mkdir(parents=True, exist_ok=True)

        with open(target, mode, encoding="utf-8") as f:
            f.write(content)

        action = "Appended to" if mode == "a" else "Wrote"
        return f"{action} file '{target}' ({len(content)} characters)."
    except PermissionError:
        return f"Error: Permission denied writing to '{file_path}'."
    except Exception as e:
        return f"Error writing file '{file_path}': {str(e)}"


# Export list of all file management tools for easy binding to LangChain/LangGraph
FILE_TOOLS = [
    list_directory,
    navigate_to_directory,
    read_file,
    write_file,
    pdf_to_ocr,
    image_to_ocr,
    DuckDuckGoSearchResults(),
]
tools_by_name = {tool.name: tool for tool in FILE_TOOLS}