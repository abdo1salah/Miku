"""Generate README demo screenshots (SVG) and a text transcript."""

from __future__ import annotations

from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from personal_assistant.providers import PROVIDERS
from personal_assistant.setup_tui import BANNER

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SCREENSHOTS = DOCS / "screenshots"


def _console() -> Console:
    return Console(record=True, width=100, force_terminal=True)


def generate_setup() -> None:
    console = _console()
    body = Text()
    body.append(BANNER.strip("\n") + "\n\n", style="bold cyan")
    body.append("AI provider setup", style="bold white")
    body.append("\nConfigure hosted models or keep everything local.", style="dim")
    console.print(Panel(body, border_style="cyan", box=box.ROUNDED, padding=(1, 3)))

    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Setting", style="dim", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("Chat provider", "NVIDIA NIM")
    table.add_row("Chat model", "nvidia/nemotron-3.5-bolt-e4b")
    table.add_row("API key", "configured")
    table.add_row("OCR provider", "NVIDIA NIM")
    table.add_row("OCR model", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    table.add_row("Config", "~/.config/miku/config.json")
    table.add_row("Secrets", "~/.config/miku/secrets.env")
    console.print(
        Panel(table, title="Current setup", border_style="green", box=box.ROUNDED)
    )

    console.print()
    console.print("[bold cyan]Choose a provider[/bold cyan]")
    groups = {
        "Local": ["Ollama (local)", "LM Studio (local)"],
        "Cloud": [
            "NVIDIA NIM",
            "OpenAI",
            "Anthropic",
            "Google Gemini",
            "Groq",
            "OpenRouter",
            "DeepSeek",
            "Mistral AI",
            "xAI Grok",
            "Together AI",
            "Fireworks AI",
        ],
        "Other": ["Custom OpenAI-compatible"],
    }
    for group, items in groups.items():
        console.print(f"[dim]  {group}[/dim]")
        for item in items:
            selected = item == "NVIDIA NIM"
            marker = ">" if selected else " "
            style = "bold cyan" if selected else "white"
            console.print(f"  [{style}]{marker} {item}[/{style}]")
    console.print()
    console.print("[dim]> Use arrow keys, type to search, Enter to select[/dim]")

    text = console.export_text(styles=False)
    console.save_svg(SCREENSHOTS / "setup.svg", title="personal-assistant setup")
    (DOCS / "demo-setup.txt").write_text(text, encoding="utf-8")


def generate_providers() -> None:
    console = _console()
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
    console.save_svg(SCREENSHOTS / "providers.svg", title="personal-assistant providers")


def generate_doctor() -> None:
    console = _console()
    table = Table(title="Miku doctor", box=box.ROUNDED, border_style="cyan")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details", style="dim")

    rows = [
        ("Python", "[green]ok[/green]", "3.11.16"),
        ("Config dir", "[green]ok[/green]", "~/.config/miku"),
        ("Data dir", "[green]ok[/green]", "~/.local/share/miku"),
        ("Provider", "[green]ok[/green]", "NVIDIA NIM (nvidia)"),
        ("Chat model", "[green]ok[/green]", "nvidia/nemotron-3.5-bolt-e4b"),
        ("API key", "[green]ok[/green]", "NVIDIA_API_KEY"),
        ("Provider reachable", "[green]ok[/green]", "Connected. 14 model(s) available."),
        ("Whisper model", "[green]ok[/green]", "~/.local/share/miku/models/base.en.pt"),
        ("Piper voice", "[green]ok[/green]", "~/.local/share/miku/models/en_US-lessac-medium.onnx"),
        ("Wake word", "[green]ok[/green]", "bundled miku.onnx"),
        ("PyAudio", "[green]ok[/green]", "import ok"),
    ]
    for row in rows:
        table.add_row(*row)
    console.print(table)
    console.save_svg(SCREENSHOTS / "doctor.svg", title="personal-assistant doctor")


def main() -> None:
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    generate_setup()
    generate_providers()
    generate_doctor()
    print(f"Wrote demo assets to {DOCS}")


if __name__ == "__main__":
    main()
