"""Miku personal assistant package."""

from __future__ import annotations

__all__ = ["main", "__version__"]

__version__ = "0.1.0"


def main() -> None:
    from personal_assistant.cli import main as _main

    _main()
