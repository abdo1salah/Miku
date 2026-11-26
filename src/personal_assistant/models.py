"""Download and verify the local speech models used by Miku."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from personal_assistant.config import ASSETS_DIR, MODEL_DIR


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    size: int


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        filename="base.en.pt",
        url=(
            "https://openaipublic.azureedge.net/main/whisper/models/"
            "25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/"
            "base.en.pt"
        ),
        sha256="25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead",
        size=145_261_783,
    ),
    ModelSpec(
        filename="en_US-lessac-medium.onnx",
        url=(
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx?download=true"
        ),
        sha256="5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
        size=63_201_294,
    ),
    ModelSpec(
        filename="en_US-lessac-medium.onnx.json",
        url=(
            "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json?download=true"
        ),
        sha256="efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
        size=4_885,
    ),
)


def bundled_wakeword_path() -> Path:
    return ASSETS_DIR / "models" / "miku.onnx"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_one(
    spec: ModelSpec,
    destination: Path,
    console: Console,
    *,
    force: bool,
) -> bool:
    if destination.is_file() and not force:
        if _sha256(destination) == spec.sha256:
            console.print(f"[green]ok[/green] {spec.filename} already present")
            return True
        console.print(
            f"[yellow]warn[/yellow] {spec.filename} exists but has a different checksum; re-downloading"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with httpx.stream(
            "GET",
            spec.url,
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=30.0),
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", spec.size))
            with Progress(
                TextColumn("[bold]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(spec.filename, total=total)
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        handle.write(chunk)
                        progress.update(task, advance=len(chunk))

        digest = _sha256(partial)
        if digest != spec.sha256:
            raise RuntimeError(
                f"checksum mismatch for {spec.filename}: expected {spec.sha256}, got {digest}"
            )
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    console.print(f"[green]ok[/green] {spec.filename} downloaded")
    return True


def download_models(
    model_dir: Path | None = None,
    *,
    force: bool = False,
    console: Console | None = None,
) -> int:
    """Download missing Whisper/Piper models. Returns the number of failures."""
    console = console or Console()
    target = (model_dir or MODEL_DIR).expanduser()
    failures = 0

    for spec in MODEL_SPECS:
        try:
            _download_one(spec, target / spec.filename, console, force=force)
        except Exception as exc:
            failures += 1
            console.print(f"[red]fail[/red] {spec.filename}: {exc}")

    wakeword = bundled_wakeword_path()
    if wakeword.is_file():
        console.print(f"[green]ok[/green] wake word bundled at {wakeword}")
    else:
        failures += 1
        console.print(
            "[red]fail[/red] bundled wake word model is missing; reinstall the package"
        )

    console.print(f"[dim]Models directory: {target}[/dim]")
    return failures


def model_status(model_dir: Path | None = None) -> list[tuple[str, Path, bool]]:
    target = (model_dir or MODEL_DIR).expanduser()
    status = [
        (spec.filename, target / spec.filename, (target / spec.filename).is_file())
        for spec in MODEL_SPECS
    ]
    wakeword = bundled_wakeword_path()
    status.append(("miku.onnx", wakeword, wakeword.is_file()))
    return status
