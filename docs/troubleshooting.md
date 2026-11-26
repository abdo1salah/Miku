# Troubleshooting

Start with:

```bash
personal-assistant doctor
```

It checks Python, the config/data directories, provider reachability, local
models, and PyAudio.

## The setup wizard exits immediately

The TUI needs an interactive terminal. Run it directly in a terminal, not from a
non-interactive script or a pipe.

## `personal-assistant: command not found`

Inside the repository, use `uv run personal-assistant ...`. To install it as a
tool:

```bash
uv tool install .
personal-assistant setup
```

## Ollama is not reachable

```bash
ollama serve
ollama list
```

Then check that the base URL matches (default `http://localhost:11434`). Run
`personal-assistant doctor` to see the resolved URL and model.

## A cloud provider rejects the API key

- Re-run `personal-assistant setup` and paste the key again.
- Check the key name in `~/.config/miku/secrets.env`.
- `personal-assistant config` shows which key names are configured.
- Environment variables override the secrets file; a stale `NVIDIA_API_KEY`,
  `OPENAI_API_KEY`, etc. can win. Unset it if needed.

## PyAudio / PortAudio errors

On Debian/Ubuntu:

```bash
sudo apt install portaudio19-dev
```

Then reinstall the Python environment:

```bash
uv sync --reinstall
```

Miku suppresses ALSA/JACK C-level noise while opening the microphone, but real
device errors still surface.

## Missing speech models

```bash
personal-assistant download-models
```

The command writes to `~/.local/share/miku/models/` and verifies SHA-256.
`personal-assistant doctor` shows the exact paths in use. If you have local
models in the repository's `models/` directory, Miku prefers them for source
checkouts.

## Wake word is not detected

- Speak the wake word clearly: **“Miku”**.
- The default threshold is `0.15`. You can adjust it in `config.json` with
  `wakeword_threshold`.
- The bundled model is `miku.onnx`; retrain it with
  `notebooks/train_miku_wakeword.ipynb` if you want a different phrase.
- Check that the microphone is the system default input.

## OCR is slow or empty

- Cloud vision models are usually much faster than a local `glm-ocr` model.
- Large images are downscaled to 2048 px; use `--max-dimension` with
  `personal-assistant ocr` to change that.
- Scanned PDFs are rendered page by page and can take time.
- If the model returns separator lines or blank noise, Miku cleans them, but a
  better vision model may be needed for difficult scans.

## Checkpoints or memory grow too large

List sessions:

```bash
personal-assistant sessions list
```

Delete one or all:

```bash
personal-assistant sessions clear miku_text_session
personal-assistant sessions clear --all
```

Memory is separate:

```bash
personal-assistant memory list
personal-assistant memory delete --id 12
```

OCR pages are written to a temporary directory and deleted after each page, so
new checkpoints should stay small even for large PDFs. Old checkpoints created
before that change may still contain base64 pages; clearing those sessions
reclaims the space.

## Reset everything

Back up anything you want to keep, then remove:

```bash
rm -rf ~/.config/miku ~/.local/share/miku
```

On macOS, use `~/Library/Application Support/miku`; on Windows, use
`%APPDATA%\miku` and `%LOCALAPPDATA%\miku`.

## Custom config or data locations

```bash
export MIKU_CONFIG_DIR=/path/to/config
export MIKU_DATA_DIR=/path/to/data
personal-assistant doctor
```

## Tests fail locally

- Unit tests should not need a microphone or network:

  ```bash
  uv run pytest
  ```

- Integration tests are skipped by default. Run them explicitly:

  ```bash
  NVIDIA_API_KEY=... uv run pytest -m integration
  ```

- The web-search integration tests make real network calls.
