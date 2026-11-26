"""Command-line entry points for the Miku personal assistant."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.table import Table

from personal_assistant.setup_tui import (
    run_doctor,
    run_menu,
    run_model_setup,
    run_ocr_setup,
    run_setup,
    show_configuration,
    test_current_configuration,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
    help="Miku - a voice-first personal assistant with local STT/TTS.",
)
console = Console()


def _session_id(kind: str, session: str | None, new_session: bool) -> str:
    if session:
        return session
    if new_session:
        return f"miku_{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return f"miku_{kind}_session"


sessions_app = typer.Typer(
    help="List or clear saved conversation checkpoints.",
    no_args_is_help=True,
)
app.add_typer(sessions_app, name="sessions")

memory_app = typer.Typer(
    help="Inspect or edit long-term memory.",
    no_args_is_help=True,
)
app.add_typer(memory_app, name="memory")


@app.command()
def setup() -> None:
    """Run the interactive AI provider setup wizard."""
    raise typer.Exit(run_setup())


@app.command()
def model() -> None:
    """Change the chat provider/model."""
    raise typer.Exit(run_model_setup())


@app.command("ocr-setup")
def ocr_setup() -> None:
    """Change the vision/OCR provider/model."""
    raise typer.Exit(run_ocr_setup())


@app.command()
def providers() -> None:
    """List the supported AI providers."""
    from personal_assistant.providers import PROVIDERS

    table = Table(title="Supported providers", box=box.ROUNDED, border_style="cyan")
    table.add_column("ID", style="bold")
    table.add_column("Provider")
    table.add_column("Type")
    table.add_column("Default chat model", style="dim")
    table.add_column("Default OCR model", style="dim")
    for provider in PROVIDERS.values():
        table.add_row(
            provider.id,
            provider.label,
            "local" if provider.local else "cloud",
            provider.default_model or "-",
            provider.default_vision_model or "-",
        )
    console.print(table)


@app.command()
def config() -> None:
    """Show the saved configuration (secrets are masked)."""
    show_configuration()


@app.command()
def doctor() -> None:
    """Check the environment, provider, keys, and local models."""
    raise typer.Exit(run_doctor())


@app.command()
def chat(
    session: str | None = typer.Option(
        None, "--session", "-s", help="Continue a named conversation session."
    ),
    new_session: bool = typer.Option(
        False, "--new-session", help="Start a fresh conversation session."
    ),
) -> None:
    """Chat with the agent in the terminal (no microphone)."""
    from personal_assistant.text_mode import main as text_main

    text_main(_session_id("text", session, new_session))


@app.command()
def voice(
    session: str | None = typer.Option(
        None, "--session", "-s", help="Continue a named conversation session."
    ),
    new_session: bool = typer.Option(
        False, "--new-session", help="Start a fresh conversation session."
    ),
) -> None:
    """Start the always-listening voice assistant."""
    from personal_assistant.loop import main as voice_main

    voice_main(_session_id("voice", session, new_session))


@app.command()
def menu() -> None:
    """Open the setup menu."""
    raise typer.Exit(run_menu())


@app.command()
def test() -> None:
    """Test the currently configured provider."""
    raise typer.Exit(test_current_configuration())


@sessions_app.command("list")
def sessions_list() -> None:
    """List saved conversation sessions."""
    from personal_assistant.agent.graph import list_sessions

    rows = list_sessions()
    if not rows:
        console.print("[dim]No saved sessions.[/dim]")
        return
    table = Table(title="Saved sessions", box=box.ROUNDED, border_style="cyan")
    table.add_column("Thread ID", style="bold")
    table.add_column("Checkpoints", justify="right")
    table.add_column("Latest", style="dim")
    for row in rows:
        table.add_row(
            row["thread_id"],
            str(row["checkpoints"]),
            str(row["latest_checkpoint"] or ""),
        )
    console.print(table)


@sessions_app.command("clear")
def sessions_clear(
    thread_id: str | None = typer.Argument(
        None, help="Thread ID to delete."
    ),
    all_sessions: bool = typer.Option(
        False, "--all", help="Delete every saved session."
    ),
) -> None:
    """Delete saved conversation checkpoints."""
    from personal_assistant.agent.graph import clear_all_sessions, clear_session

    if all_sessions:
        if not typer.confirm("Delete all saved conversation checkpoints?"):
            raise typer.Abort()
        count = clear_all_sessions()
        console.print(f"[green]Cleared {count} checkpoint row(s).[/green]")
        return
    if not thread_id:
        console.print("[red]Provide a thread ID or use --all.[/red]")
        raise typer.Exit(1)
    count = clear_session(thread_id)
    console.print(
        f"[green]Cleared {count} checkpoint row(s) for {thread_id}.[/green]"
    )


@memory_app.command("list")
def memory_list() -> None:
    """List all stored memories."""
    from personal_assistant.tools.memory_tool import search_memory

    console.print(search_memory.invoke({"query": ""}))


@memory_app.command("search")
def memory_search(query: str = typer.Argument(..., help="Text to search for.")) -> None:
    """Search stored memories."""
    from personal_assistant.tools.memory_tool import search_memory

    console.print(search_memory.invoke({"query": query}))


@memory_app.command("add")
def memory_add(
    content: str = typer.Argument(..., help="Fact or preference to remember."),
    tags: str = typer.Option("", "--tags", "-t", help="Comma-separated tags."),
) -> None:
    """Save a new memory."""
    from personal_assistant.tools.memory_tool import save_memory

    console.print(save_memory.invoke({"content": content, "tags": tags}))


@memory_app.command("delete")
def memory_delete(
    memory_id: int = typer.Option(0, "--id", help="Memory ID to delete."),
    fact: str = typer.Option("", "--fact", help="Delete memories matching this text."),
) -> None:
    """Delete a memory by ID or matching text."""
    from personal_assistant.tools.memory_tool import delete_memory

    console.print(delete_memory.invoke({"memory_id": memory_id, "fact": fact}))


@app.command("download-models")
def download_models_command(
    force: bool = typer.Option(
        False, "--force", help="Re-download even if the file already exists."
    ),
    model_dir: Path | None = typer.Option(
        None, "--model-dir", help="Override the model directory."
    ),
) -> None:
    """Download Whisper and Piper models into the user data directory."""
    from personal_assistant.models import download_models

    failures = download_models(model_dir=model_dir, force=force, console=console)
    raise typer.Exit(1 if failures else 0)


@app.command()
def version() -> None:
    """Print the installed version."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        current = pkg_version("personal-assistant")
    except PackageNotFoundError:
        current = "0.1.0"
    console.print(f"personal-assistant {current}")


@app.command()
def ocr(
    image: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    provider: str | None = typer.Option(None, help="Override the OCR provider."),
    model: str | None = typer.Option(None, help="Override the OCR model."),
    max_dimension: int = typer.Option(2048, help="Downscale the longest edge to this size."),
) -> None:
    """Extract text from an image using the configured vision model."""
    from langchain_core.messages import HumanMessage

    from personal_assistant.agent.llm import get_ocr_model
    from personal_assistant.config import get_settings
    from personal_assistant.tools.image_tool import image_to_ocr
    from personal_assistant.tools.ocr_node import _content_to_text, clean_ocr_text

    encoded = image_to_ocr.invoke(
        {"image_path": str(image), "max_dimension": max_dimension}
    )
    if isinstance(encoded, str):
        console.print(f"[red]{encoded}[/red]")
        raise typer.Exit(1)

    settings = get_settings()
    updates = {}
    if provider:
        updates["ocr_provider"] = provider
    if model:
        updates["ocr_model"] = model
    if updates:
        settings = settings.model_copy(update=updates)

    vision_model = get_ocr_model(settings)
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Extract all text from this image accurately."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded[0]}"},
            },
        ]
    )
    with console.status("Running OCR..."):
        response = vision_model.invoke([message])
    text = clean_ocr_text(_content_to_text(response.content))
    if not text:
        console.print("[yellow]No text detected.[/yellow]")
        raise typer.Exit(0)
    console.print(text)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
