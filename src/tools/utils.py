"""Shared utility helpers for tool implementations."""

from pathlib import Path


def resolve_path(path_str: str) -> Path:
    """Expands user tilde and resolves path against the current working directory."""
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    return path
