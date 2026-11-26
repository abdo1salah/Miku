# Miku

**A voice-first, local-first personal assistant with a pluggable LLM brain.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Providers](https://img.shields.io/badge/providers-14-orange)
![Local voice](https://img.shields.io/badge/local%20voice-Whisper%20%2B%20Piper-6f42c1)

Miku listens for the wake word **“Miku”**, transcribes speech locally with Whisper,
reasons through a LangGraph agent, reads images and PDFs with a vision model, and
speaks back through Piper. The speech stack runs on your machine. The reasoning
model can be a hosted provider such as NVIDIA NIM, OpenAI, Anthropic, or Gemini,
or a fully local Ollama/LM Studio model.

<p align="center">
  <img src="docs/screenshots/setup.svg" alt="Miku provider setup TUI" width="820">
</p>

## Highlights

- **Hermes-style setup TUI** with arrow-key provider selection, masked API-key
  entry, live model discovery, and a separate vision/OCR provider.
- **14 providers** behind one interface: NVIDIA NIM, OpenAI, Anthropic, Google
  Gemini, Groq, OpenRouter, DeepSeek, Mistral, xAI, Together, Fireworks, Ollama,
  LM Studio, and any OpenAI-compatible endpoint.
- **Local voice stack**: Whisper STT, Piper TTS, Silero VAD, and a LiveKit
  wake-word model. Barge-in and follow-up windows are built in.
- **Speech-safe output**: markdown, bullets, URLs, symbols, and emoji are
  stripped before TTS, and spoken replies are capped at two sentences.
- **Image and PDF understanding**: EXIF orientation, transparency flattening,
  CMYK/palette/grayscale normalization, downscaling, scanned-PDF detection, and
  page-by-page OCR with artifact cleanup.
- **Durable conversations**: LangGraph checkpoints in SQLite, named sessions,
  and a `sessions` CLI for inspecting or clearing them.
- **Long-term memory**: SQLite + FTS5 with duplicate detection and `memory`
  commands for list/search/add/delete.
- **Practical tools**: file listing, navigation, read/write, web search, page
  fetching, PDF extraction, image OCR, and memory.
- **No secrets in the repo**: API keys live in a private `secrets.env`; runtime
  state and downloaded models live in the per-user data directory.

## Demo

| Provider setup | Provider registry | Health check |
| --- | --- | --- |
| <img src="docs/screenshots/setup.svg" alt="Provider setup" width="360"> | <img src="docs/screenshots/providers.svg" alt="Provider registry" width="360"> | <img src="docs/screenshots/doctor.svg" alt="Doctor output" width="360"> |

A plain-text transcript is available at [`docs/demo-setup.txt`](docs/demo-setup.txt).
Regenerate the assets with:

```bash
uv run python scripts/generate_demo_assets.py
```

## Quickstart

### Prerequisites

- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/)
- A microphone and speakers for voice mode
- On Linux, PortAudio for PyAudio:

```bash
sudo apt install portaudio19-dev
```

### Install

```bash
git clone <your-repo-url>
cd personal-assistant
uv sync
```

### Configure a provider

```bash
uv run personal-assistant setup
```

The wizard writes non-secret settings to `~/.config/miku/config.json` and API
keys to `~/.config/miku/secrets.env` (mode `0600`). You can also choose Ollama
and keep the whole stack local.

### Download the speech models

```bash
uv run personal-assistant download-models
```

This downloads and SHA-256 verifies:

- `base.en.pt` (OpenAI Whisper)
- `en_US-lessac-medium.onnx` + `.onnx.json` (Piper)

The custom wake-word model is bundled inside the package.

### Check everything

```bash
uv run personal-assistant doctor
```

If something is not working, see
[`docs/troubleshooting.md`](docs/troubleshooting.md).

### Chat or talk

```bash
uv run personal-assistant chat
uv run personal-assistant voice
```

### Read an image or PDF

```bash
uv run personal-assistant ocr path/to/invoice.png
```

Inside chat or voice mode, just ask:

> “Read the invoice in my Downloads folder and summarize the total.”

The agent selects `image_to_ocr` or `pdf_to_ocr` automatically.

## Providers

Run `personal-assistant providers` for the live table. The built-in registry:

| ID | Provider | Type | Default chat model | Default vision model |
| --- | --- | --- | --- | --- |
| `nvidia` | NVIDIA NIM | cloud | `nvidia/nemotron-3.5-bolt-e4b` | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| `openai` | OpenAI | cloud | `gpt-4o-mini` | `gpt-4o-mini` |
| `anthropic` | Anthropic | cloud | `claude-sonnet-4-5` | `claude-sonnet-4-5` |
| `google` | Google Gemini | cloud | `gemini-2.5-flash` | `gemini-2.5-flash` |
| `groq` | Groq | cloud | `llama-3.3-70b-versatile` | `meta-llama/llama-4-scout-17b-16e-instruct` |
| `openrouter` | OpenRouter | cloud | `openrouter/auto` | `openrouter/auto` |
| `deepseek` | DeepSeek | cloud | `deepseek-chat` | `deepseek-chat` |
| `mistral` | Mistral AI | cloud | `mistral-large-latest` | `pixtral-large-latest` |
| `xai` | xAI Grok | cloud | `grok-2-latest` | `grok-2-vision-latest` |
| `together` | Together AI | cloud | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` |
| `fireworks` | Fireworks AI | cloud | `accounts/fireworks/models/llama-v3p3-70b-instruct` | `accounts/fireworks/models/llama-v3p2-11b-vision-instruct` |
| `ollama` | Ollama | local | `qwen3:4b-instruct-32k` | `glm-ocr:latest` |
| `lmstudio` | LM Studio | local | choose at setup | choose at setup |
| `custom` | Custom OpenAI-compatible | cloud | choose at setup | choose at setup |

Provider details, environment variables, and extension notes are in
[`docs/providers.md`](docs/providers.md).

## How it works

```mermaid
flowchart LR
    Mic[Microphone] --> Wake[LiveKit wake word]
    Wake --> VAD[Silero VAD]
    VAD --> STT[Whisper STT]
    STT --> Agent[LangGraph agent]
    Agent --> Model[Chat model]
    Agent --> Tools[Tools]
    Tools --> OCR[Image / PDF OCR]
    Tools --> Files[Files]
    Tools --> Web[Web search]
    Tools --> Memory[(SQLite memory)]
    Agent --> TTS[Piper TTS]
    TTS --> Speaker[Speaker]
    Agent <--> Checkpoints[(SQLite checkpoints)]
```

The graph alternates between a model node and a tool node. Image/PDF tools
persist page data to temporary files, OCR processes one page at a time, and the
temporary files are deleted after each page. This keeps conversation checkpoints
small even for large scanned documents.

More detail: [`docs/architecture.md`](docs/architecture.md).

## Data and privacy

Miku never writes secrets into the repository.

| What | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Settings | `~/.config/miku/config.json` | `~/Library/Application Support/miku/config.json` | `%APPDATA%\miku\config.json` |
| Secrets | `~/.config/miku/secrets.env` | `~/Library/Application Support/miku/secrets.env` | `%APPDATA%\miku\secrets.env` |
| State | `~/.local/share/miku/` | `~/Library/Application Support/miku/` | `%LOCALAPPDATA%\miku\` |
| Models | `~/.local/share/miku/models/` | `~/Library/Application Support/miku/models/` | `%LOCALAPPDATA%\miku\models\` |

Override the locations with `MIKU_CONFIG_DIR` and `MIKU_DATA_DIR`.

State includes `checkpoints.db` (conversation history) and `memory.db`
(long-term facts). The wake-word model is bundled with the package; Whisper and
Piper models are downloaded on demand.

Cloud providers receive the text, images, or PDF pages you ask them to process.
Use Ollama or LM Studio if you want reasoning to stay entirely local.

## Memory and sessions

```bash
personal-assistant memory list
personal-assistant memory search mango
personal-assistant memory add "User's favorite fruit is mango" --tags food
personal-assistant memory delete --id 3

personal-assistant sessions list
personal-assistant sessions clear miku_text_session
personal-assistant sessions clear --all
```

Use a named or fresh conversation:

```bash
personal-assistant chat --session project-planning
personal-assistant chat --new-session
personal-assistant voice --new-session
```

Memory search uses SQLite FTS5 when available and falls back to `LIKE` queries.

## Image and PDF pipeline

- PNG, JPEG, WebP, BMP, TIFF, GIF, PPM, and PGM are supported.
- EXIF orientation is applied before OCR.
- Transparent, palette, CMYK, and grayscale images are normalized to RGB.
- Images are downscaled to 2048 px on the longest edge by default.
- Animated GIFs use the first frame.
- Scanned/image-heavy PDFs are rendered page by page; text PDFs are extracted
  directly with PyMuPDF.
- OCR output is cleaned of separator artifacts and repeated blank lines.
- Errors are returned as readable tool messages instead of crashing the graph.

## Development

```bash
uv sync
uv sync --extra faster-whisper  # optional CTranslate2 Whisper provider
uv run pytest                 # unit tests; integration tests are skipped
uv run pytest -m integration  # live-provider/network tests
uv run ruff check .
uv build                      # wheel + sdist in dist/
```

The integration OCR test uses `NVIDIA_API_KEY` when present. The web-search
tests make real network calls.

### Project layout

```text
src/personal_assistant/
  agent/       LangGraph graph, state, prompts, model factories
  tools/       file, image, PDF, web, memory tools + OCR node
  stt/         Whisper / faster-whisper providers
  tts/         Piper provider
  vad/         Silero VAD
  wakeword/    LiveKit wake-word provider
  assets/      bundled wake-word model
  cli.py       Typer commands
  config.py    settings, secrets, XDG paths, legacy migration
  models.py    model download + checksum verification
  providers.py provider registry
  setup_tui.py Hermes-style setup/menu/doctor
tests/         unit tests
scripts/       manual checks and demo-asset generation
docs/          architecture, providers, troubleshooting, demo assets
```

## Limitations

- The wake-word model is a custom `miku.onnx`; retrain it with
  `notebooks/train_miku_wakeword.ipynb` if you want a different phrase.
- Voice mode needs working microphone/speaker devices and PortAudio.
- Cloud providers send data to their APIs; local providers have their own
  hardware requirements.
- The UI is terminal-only. There is no desktop or web frontend.
- OCR quality depends on the chosen vision model.

## License

MIT. See [`LICENSE`](LICENSE).

The bundled wake-word model and downloaded speech models keep their respective
upstream licenses. See [`NOTICE`](NOTICE).

## Acknowledgments

OpenAI Whisper, Piper, Silero VAD, LiveKit, LangGraph, LangChain, Rich,
Questionary, PyMuPDF, and the open model providers that make local-first
assistants practical.
