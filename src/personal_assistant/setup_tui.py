"""Hermes-style interactive setup TUI for choosing an AI provider."""

from __future__ import annotations

import json
import os
import platform
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import questionary
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from personal_assistant.config import (
    CONFIG_PATH,
    SECRETS_PATH,
    USER_DATA_DIR,
    load_secrets,
    load_user_config,
    save_secret,
    save_user_config,
    user_config_dir,
)
from personal_assistant.providers import (
    PROVIDERS,
    Provider,
    ProviderError,
    fetch_models,
    get_provider,
    resolve_api_key,
    resolve_base_url,
    resolve_model,
    test_connection,
)

console = Console()

_LOCAL_IDS = ("ollama", "lmstudio")
_CLOUD_IDS = (
    "nvidia",
    "openai",
    "anthropic",
    "google",
    "groq",
    "openrouter",
    "deepseek",
    "mistral",
    "xai",
    "together",
    "fireworks",
)
_OTHER_IDS = ("custom",)

BANNER = r"""
 __  __ ___ _  __ _   _
|  \/  |_ _| |/ /| | | |
| |\/| || || ' < | |_| |
|_|  |_|___|_|\_\ \___/
"""


def _ask(prompt: Any) -> Any:
    try:
        return prompt.ask()
    except (KeyboardInterrupt, EOFError):
        return None


def _print_banner() -> None:
    body = Text()
    body.append(BANNER.strip("\n") + "\n\n", style="bold cyan")
    body.append("AI provider setup", style="bold white")
    body.append("\nConfigure hosted models or keep everything local.", style="dim")
    console.print(Panel(body, border_style="cyan", box=box.ROUNDED, padding=(1, 3)))


def _provider_choices(current: str | None = None) -> list[Any]:
    choices: list[Any] = []

    def add_group(title: str, ids: Iterable[str]) -> None:
        choices.append(questionary.Separator(f"  {title}"))
        for provider_id in ids:
            provider = PROVIDERS[provider_id]
            suffix = "  [local]" if provider.local else ""
            label = f"{provider.label}{suffix}"
            choices.append(
                questionary.Choice(
                    title=label,
                    value=provider.id,
                    checked=(provider.id == current),
                )
            )

    add_group("Local", _LOCAL_IDS)
    add_group("Cloud", _CLOUD_IDS)
    add_group("Other", _OTHER_IDS)
    choices.append(questionary.Separator(" "))
    choices.append(questionary.Choice(title="Cancel", value=None))
    return choices


def _select_provider(current: str | None = None) -> str | None:
    provider_id = _ask(
        questionary.select(
            "Choose a provider:",
            choices=_provider_choices(current),
            default=current if current in PROVIDERS else "nvidia",
            use_search_filter=True,
            use_jk_keys=False,
            instruction="(type to search, arrows to move, enter to select)",
        )
    )
    if not provider_id:
        return None
    return str(provider_id)


def _ask_api_key(provider: Provider, current_key: str) -> str:
    optional = not provider.requires_key
    if optional and provider.id != "custom":
        return ""
    if provider.docs_url:
        console.print(f"[dim]Get a key: {provider.docs_url}[/dim]")
    if current_key:
        console.print(
            f"[dim]A {provider.label} key is already saved. Press Enter to keep it.[/dim]"
        )
    while True:
        value = _ask(
            questionary.password(
                f"Paste your {provider.label} API key"
                + (" (Enter to keep current):" if current_key else ":")
            )
        )
        if value is None:
            return current_key
        value = value.strip()
        if value:
            return value
        if current_key:
            return current_key
        if optional:
            return ""
        console.print("[yellow]An API key is required for this provider.[/yellow]")


def _ask_base_url(provider: Provider, current: str = "") -> str:
    if provider.id not in ("custom", "lmstudio"):
        return provider.base_url
    default = current or provider.base_url
    while True:
        value = _ask(
            questionary.text(
                f"{provider.label} base URL (include /v1 if needed):",
                default=default,
            )
        )
        if value is None:
            return default
        value = value.strip() or default
        if value:
            return value
        console.print("[yellow]A base URL is required for this provider.[/yellow]")


def _fetch_models_safe(
    provider: Provider, base_url: str, api_key: str
) -> list[str]:
    console.print(
        f"[dim]Contacting {provider.label} to list models...[/dim]"
    )
    try:
        models = fetch_models(provider, base_url=base_url, api_key=api_key)
        console.print(f"[green]Found {len(models)} model(s).[/green]")
        return models
    except ProviderError as exc:
        console.print(f"[yellow]Could not list models: {exc}[/yellow]")
        console.print("[dim]Falling back to the built-in model suggestions.[/dim]")
        return list(provider.models)


def _model_choices(
    provider: Provider,
    models: list[str],
    current: str,
    *,
    for_ocr: bool,
) -> list[Any]:
    vision = set(provider.vision_models)
    if for_ocr:
        candidates = [current, *provider.vision_models, *provider.models, *models]
    else:
        candidates = [current, *provider.models, *models, *provider.vision_models]
    ordered: list[str] = []
    for name in candidates:
        if name and name not in ordered:
            ordered.append(name)
    choices: list[Any] = []
    for name in ordered:
        is_vision = name in vision
        title = f"{name}  (vision)" if is_vision and for_ocr else name
        choices.append(questionary.Choice(title=title, value=name))
    choices.append(questionary.Separator(" "))
    choices.append(questionary.Choice(title="Enter a model name manually", value="__manual__"))
    choices.append(questionary.Choice(title="Back", value=None))
    return choices


def _choose_model(
    provider: Provider,
    models: list[str],
    current: str,
    *,
    for_ocr: bool,
) -> str | None:
    message = "Choose the vision/OCR model:" if for_ocr else "Choose the chat model:"
    value = _ask(
        questionary.select(
            message,
            choices=_model_choices(provider, models, current, for_ocr=for_ocr),
            default=current if current else None,
            use_search_filter=True,
            use_jk_keys=False,
            instruction="(type to search, arrows to move, enter to select)",
        )
    )
    if value is None:
        return None
    if value == "__manual__":
        typed = _ask(
            questionary.text(
                "Model name:",
                default=current or provider.default_model,
            )
        )
        if typed is None:
            return None
        return typed.strip() or current or provider.default_model
    return str(value)


def _configure_provider(
    *,
    current_provider: str = "",
    current_model: str = "",
    current_base_url: str = "",
    for_ocr: bool = False,
    title: str = "",
) -> dict[str, str] | None:
    if title:
        console.rule(f"[bold cyan]{title}[/bold cyan]")

    provider_id = _select_provider(current_provider)
    if provider_id is None:
        return None
    provider = get_provider(provider_id)

    existing_key = resolve_api_key(provider)
    api_key = _ask_api_key(provider, existing_key)
    base_url = _ask_base_url(provider, current_base_url or provider.base_url)
    models = _fetch_models_safe(provider, base_url, api_key)
    if for_ocr:
        suggested = current_model or provider.default_vision_model
    else:
        suggested = current_model
    model = _choose_model(
        provider,
        models,
        suggested,
        for_ocr=for_ocr,
    )
    if model is None:
        return None

    return {
        "provider": provider.id,
        "model": model,
        "base_url": base_url,
        "api_key": api_key,
        "api_key_env": provider.api_key_env,
    }


def _save_configuration(
    *,
    chat: dict[str, str] | None = None,
    ocr: dict[str, str] | None = None,
) -> None:
    if chat:
        if chat.get("api_key_env") and chat.get("api_key"):
            save_secret(chat["api_key_env"], chat["api_key"])
        config_update: dict[str, Any] = {
            "provider": chat["provider"],
            "model": chat["model"],
            "base_url": chat["base_url"],
        }
        if chat["provider"] == "ollama":
            config_update["ollama_model"] = chat["model"]
            config_update["ollama_base_url"] = chat["base_url"]
        save_user_config(config_update)

    if ocr:
        if ocr.get("api_key_env") and ocr.get("api_key"):
            save_secret(ocr["api_key_env"], ocr["api_key"])
        save_user_config(
            {
                "ocr_provider": ocr["provider"],
                "ocr_model": ocr["model"],
                "ocr_base_url": ocr["base_url"],
            }
        )


def _current_ocr_config() -> tuple[str, str, str]:
    config = load_user_config()
    provider_id = config.get("ocr_provider") or config.get("provider") or ""
    provider = PROVIDERS.get(provider_id)
    model = config.get("ocr_model") or (
        provider.default_vision_model if provider else ""
    )
    base_url = config.get("ocr_base_url") or (provider.base_url if provider else "")
    return provider_id, model or "", base_url or ""


def _summary_table(config: dict[str, Any] | None = None) -> Table:
    config = config or load_user_config()
    provider_id = config.get("provider", "ollama")
    provider = PROVIDERS.get(provider_id)
    ocr_provider_id, ocr_model, _ = _current_ocr_config()
    ocr_provider = PROVIDERS.get(ocr_provider_id)
    secrets = load_secrets()

    key_name = provider.api_key_env if provider else ""
    key_present = bool(
        (key_name and secrets.get(key_name))
        or (key_name and os.getenv(key_name))
        or (provider and not provider.requires_key)
    )

    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Setting", style="dim", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("Chat provider", provider.label if provider else provider_id)
    table.add_row("Chat model", config.get("model") or (provider.default_model if provider else "-"))
    table.add_row("API key", "configured" if key_present else "missing")
    table.add_row(
        "OCR provider",
        ocr_provider.label if ocr_provider else (ocr_provider_id or "-"),
    )
    table.add_row("OCR model", ocr_model or "-")
    table.add_row("Config", str(CONFIG_PATH))
    table.add_row("Secrets", str(SECRETS_PATH))
    return table


def _print_summary() -> None:
    console.print(Panel(_summary_table(), title="Current setup", border_style="green", box=box.ROUNDED))


def _run_connection_test(
    provider_id: str,
    base_url: str,
    api_key: str,
) -> bool:
    try:
        provider = get_provider(provider_id)
    except ProviderError as exc:
        console.print(f"[red]{exc}[/red]")
        return False
    ok, message = test_connection(provider, base_url=base_url, api_key=api_key)
    if ok:
        console.print(f"[green]{provider.label}: {message}[/green]")
    else:
        console.print(f"[red]{provider.label}: {message}[/red]")
    return ok


def run_setup() -> int:
    if not sys.stdin.isatty():
        console.print(
            "[red]The setup wizard needs an interactive terminal.[/red]"
        )
        return 1

    _print_banner()
    _print_summary()

    config = load_user_config()
    chat = _configure_provider(
        current_provider=config.get("provider", ""),
        current_model=config.get("model", ""),
        current_base_url=config.get("base_url", ""),
        title="Chat provider",
    )
    if chat is None:
        console.print("[yellow]Setup cancelled.[/yellow]")
        return 1

    ocr_provider_id, ocr_model, ocr_base_url = _current_ocr_config()
    use_separate_ocr = _ask(
        questionary.confirm(
            "Use a separate vision model for image/PDF OCR?",
            default=bool(ocr_provider_id and ocr_provider_id != chat["provider"]),
        )
    )
    ocr: dict[str, str] | None = None
    if use_separate_ocr:
        ocr = _configure_provider(
            current_provider=ocr_provider_id or chat["provider"],
            current_model=ocr_model,
            current_base_url=ocr_base_url,
            for_ocr=True,
            title="Vision / OCR provider",
        )
        if ocr is None:
            console.print("[yellow]OCR configuration cancelled; keeping defaults.[/yellow]")
    else:
        provider = get_provider(chat["provider"])
        ocr = {
            "provider": chat["provider"],
            "model": provider.default_vision_model or chat["model"],
            "base_url": chat["base_url"],
            "api_key": chat["api_key"],
            "api_key_env": chat["api_key_env"],
        }

    _save_configuration(chat=chat, ocr=ocr)
    console.print()
    console.print("[green]Configuration saved.[/green]")
    _print_summary()

    should_test = _ask(questionary.confirm("Test the connection now?", default=True))
    if should_test:
        _run_connection_test(chat["provider"], chat["base_url"], chat["api_key"])
        if ocr:
            _run_connection_test(ocr["provider"], ocr["base_url"], ocr["api_key"])

    console.print()
    console.print("[bold cyan]Next steps[/bold cyan]")
    console.print("  personal-assistant chat    # text chat")
    console.print("  personal-assistant voice   # voice assistant")
    console.print("  personal-assistant doctor  # health check")
    return 0


def run_model_setup() -> int:
    if not sys.stdin.isatty():
        console.print("[red]This command needs an interactive terminal.[/red]")
        return 1

    _print_banner()
    _print_summary()
    config = load_user_config()
    chat = _configure_provider(
        current_provider=config.get("provider", ""),
        current_model=config.get("model", ""),
        current_base_url=config.get("base_url", ""),
        title="Chat provider",
    )
    if chat is None:
        console.print("[yellow]Cancelled.[/yellow]")
        return 1
    _save_configuration(chat=chat)
    _print_summary()
    if _ask(questionary.confirm("Test the connection now?", default=True)):
        _run_connection_test(chat["provider"], chat["base_url"], chat["api_key"])
    return 0


def run_ocr_setup() -> int:
    if not sys.stdin.isatty():
        console.print("[red]This command needs an interactive terminal.[/red]")
        return 1

    _print_banner()
    _print_summary()
    ocr_provider_id, ocr_model, ocr_base_url = _current_ocr_config()
    ocr = _configure_provider(
        current_provider=ocr_provider_id,
        current_model=ocr_model,
        current_base_url=ocr_base_url,
        for_ocr=True,
        title="Vision / OCR provider",
    )
    if ocr is None:
        console.print("[yellow]Cancelled.[/yellow]")
        return 1
    _save_configuration(ocr=ocr)
    _print_summary()
    if _ask(questionary.confirm("Test the connection now?", default=True)):
        _run_connection_test(ocr["provider"], ocr["base_url"], ocr["api_key"])
    return 0


def run_menu() -> int:
    if not sys.stdin.isatty():
        console.print("[red]This command needs an interactive terminal.[/red]")
        return 1

    _print_banner()
    while True:
        console.print()
        _print_summary()
        console.print()
        choice = _ask(
            questionary.select(
                "What would you like to do?",
                choices=[
                    "Quick setup (chat + OCR)",
                    "Change chat provider/model",
                    "Change OCR/vision provider/model",
                    "Test current configuration",
                    "Show configuration details",
                    "Exit",
                ],
            )
        )
        if choice is None or choice == "Exit":
            return 0
        if choice.startswith("Quick setup"):
            run_setup()
            continue
        if choice.startswith("Change chat"):
            run_model_setup()
            continue
        if choice.startswith("Change OCR"):
            run_ocr_setup()
            continue
        if choice.startswith("Test"):
            test_current_configuration()
            continue
        if choice.startswith("Show"):
            show_configuration()


def test_current_configuration() -> int:
    config = load_user_config()
    provider_id = config.get("provider", "ollama")
    try:
        provider = get_provider(provider_id)
    except ProviderError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1
    settings = None
    try:
        from personal_assistant.config import get_settings

        settings = get_settings()
    except Exception:
        settings = None
    base_url = resolve_base_url(provider, settings) if settings else provider.base_url
    api_key = resolve_api_key(provider, settings) if settings else ""
    ok = _run_connection_test(provider.id, base_url, api_key)

    ocr_provider_id, _, ocr_base_url = _current_ocr_config()
    if ocr_provider_id and ocr_provider_id != provider_id:
        try:
            ocr_provider = get_provider(ocr_provider_id)
            ocr_key = resolve_api_key(ocr_provider, settings) if settings else ""
            ok = _run_connection_test(
                ocr_provider.id,
                ocr_base_url or ocr_provider.base_url,
                ocr_key,
            ) and ok
        except ProviderError as exc:
            console.print(f"[red]{exc}[/red]")
            ok = False
    return 0 if ok else 1


def show_configuration() -> None:
    config = load_user_config()
    secrets = load_secrets()
    redacted = dict(config)
    console.print(Panel("[bold]Config[/bold]", border_style="cyan", box=box.ROUNDED))
    console.print_json(json.dumps(redacted, indent=2, sort_keys=True))
    console.print(
        Panel("[bold]Secret keys[/bold]", border_style="yellow", box=box.ROUNDED)
    )
    if not secrets:
        console.print("[dim]No secrets saved.[/dim]")
    else:
        table = Table(box=box.SIMPLE, show_header=False)
        table.add_column("Name", style="dim")
        table.add_column("Value")
        for name in sorted(secrets):
            table.add_row(name, "***" + secrets[name][-4:])
        console.print(table)
    console.print(f"[dim]Config file: {CONFIG_PATH}[/dim]")
    console.print(f"[dim]Secrets file: {SECRETS_PATH}[/dim]")


def run_doctor() -> int:
    config = load_user_config()
    provider_id = config.get("provider", "ollama")
    try:
        provider = get_provider(provider_id)
    except ProviderError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1
    from personal_assistant.config import get_settings

    settings = get_settings()
    base_url = resolve_base_url(provider, settings)
    api_key = resolve_api_key(provider, settings)
    model = resolve_model(provider, settings)
    ocr_provider_id, ocr_model, ocr_base_url = _current_ocr_config()

    table = Table(title="Miku doctor", box=box.ROUNDED, border_style="cyan")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details", style="dim")

    def add(check: str, ok: bool | None, details: str) -> None:
        if ok is None:
            status = "[yellow]warn[/yellow]"
        else:
            status = "[green]ok[/green]" if ok else "[red]fail[/red]"
        table.add_row(check, status, details)

    add("Python", sys.version_info >= (3, 11), platform.python_version())
    config_dir = user_config_dir()
    add(
        "Config dir",
        True if config_dir.exists() else None,
        str(config_dir) if config_dir.exists() else f"{config_dir} (created on first save)",
    )
    add(
        "Data dir",
        True if USER_DATA_DIR.exists() else None,
        str(USER_DATA_DIR) if USER_DATA_DIR.exists() else f"{USER_DATA_DIR} (created on first run)",
    )
    add("Provider", bool(provider), f"{provider.label} ({provider.id})")
    add("Chat model", bool(model), model or "not set")
    add("API key", not provider.requires_key or bool(api_key), provider.api_key_env or "not required")
    add("Base URL", bool(base_url), base_url or "not set")

    reachable, message = test_connection(provider, base_url=base_url, api_key=api_key)
    add("Provider reachable", reachable, message)

    if ocr_provider_id:
        add("OCR provider", True, ocr_provider_id)
        add("OCR model", bool(ocr_model), ocr_model or "not set")

    model_paths = {
        "Whisper model": settings.whisper_model_path,
        "Piper voice": settings.piper_model_path,
        "Wake word": settings.wakeword_model_path,
    }
    missing_models: list[str] = []
    for label, path in model_paths.items():
        exists = Path(path).exists()
        add(label, exists, str(path))
        if not exists:
            missing_models.append(label)

    try:
        import pyaudio  # noqa: F401

        add("PyAudio", True, "import ok")
    except Exception as exc:
        add("PyAudio", False, str(exc))

    console.print(table)
    if missing_models:
        console.print(
            "[yellow]Missing local models: "
            + ", ".join(missing_models)
            + ". Run `personal-assistant download-models`.[/yellow]"
        )
    return 0 if reachable else 1
