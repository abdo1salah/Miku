# Providers

Miku keeps provider metadata in one place:
`src/personal_assistant/providers.py`.

Each provider is a frozen dataclass:

```python
Provider(
    id="nvidia",
    label="NVIDIA NIM",
    kind="openai",                 # openai | anthropic | ollama
    base_url="https://integrate.api.nvidia.com/v1",
    api_key_env="NVIDIA_API_KEY",
    default_model="nvidia/nemotron-3.5-bolt-e4b",
    default_vision_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
    models=(...),
    vision_models=(...),
    docs_url="...",
)
```

The setup TUI, the connection tester, and the LangChain factories all read this
registry.

## Supported providers

| ID | Label | Kind | API key env | Base URL |
| --- | --- | --- | --- | --- |
| `nvidia` | NVIDIA NIM | OpenAI-compatible | `NVIDIA_API_KEY` | `https://integrate.api.nvidia.com/v1` |
| `openai` | OpenAI | OpenAI-compatible | `OPENAI_API_KEY` | `https://api.openai.com/v1` |
| `anthropic` | Anthropic | Anthropic | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` |
| `google` | Google Gemini | OpenAI-compatible | `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `groq` | Groq | OpenAI-compatible | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` |
| `openrouter` | OpenRouter | OpenAI-compatible | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` |
| `deepseek` | DeepSeek | OpenAI-compatible | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` |
| `mistral` | Mistral AI | OpenAI-compatible | `MISTRAL_API_KEY` | `https://api.mistral.ai/v1` |
| `xai` | xAI Grok | OpenAI-compatible | `XAI_API_KEY` | `https://api.x.ai/v1` |
| `together` | Together AI | OpenAI-compatible | `TOGETHER_API_KEY` | `https://api.together.xyz/v1` |
| `fireworks` | Fireworks AI | OpenAI-compatible | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` |
| `ollama` | Ollama | Ollama | not required | `http://localhost:11434` |
| `lmstudio` | LM Studio | OpenAI-compatible | not required | `http://localhost:1234/v1` |
| `custom` | Custom | OpenAI-compatible | `CUSTOM_API_KEY` | configured at setup |

## Resolution order

For the chat provider:

1. Explicit `Settings` values (CLI overrides, environment, or tests).
2. `~/.config/miku/config.json` (`provider`, `model`, `base_url`).
3. `secrets.env` / environment for the API key.
4. Provider defaults in `providers.py`.

For OCR, the same process uses `ocr_provider`, `ocr_model`, and `ocr_base_url`.
If no OCR provider is configured, the chat provider is reused. For local Ollama,
`ollama_ocr_model` is the fallback.

## Adding a provider

Most providers are a one-entry change:

```python
Provider(
    id="myprovider",
    label="My Provider",
    kind="openai",
    base_url="https://api.example.com/v1",
    api_key_env="MYPROVIDER_API_KEY",
    default_model="my-chat-model",
    default_vision_model="my-vision-model",
    models=("my-chat-model",),
    vision_models=("my-vision-model",),
    docs_url="https://example.com/keys",
)
```

Add it to `_PROVIDERS` and, if it should appear in the TUI, add its ID to
`_CLOUD_IDS` or `_LOCAL_IDS` in `setup_tui.py`.

No factory change is needed for OpenAI-compatible and Anthropic-compatible
providers. Use `kind="ollama"` only for Ollama's native API.

## Model discovery

`fetch_models()` tries the provider's model-list endpoint:

- OpenAI-compatible: `GET {base_url}/models`
- Anthropic: `GET {base_url}/v1/models`
- Ollama: `GET {base_url}/api/tags`

If discovery fails, the TUI falls back to the curated `models` and
`vision_models` tuples. You can always type a model name manually.

## Connection testing

The TUI's “Test the connection” step and `personal-assistant test` call
`test_connection()`:

- Rejects missing base URLs for custom providers.
- Sends a minimal request to the model list or a chat completion.
- Reports a readable error instead of raising.

`personal-assistant doctor` also checks local model files and PyAudio.

## Local providers

### Ollama

```bash
ollama serve
ollama pull qwen3:4b-instruct-32k
ollama pull glm-ocr:latest
personal-assistant setup   # choose Ollama (local)
```

The default Ollama base URL is `http://localhost:11434`.

### LM Studio

Start the local server in LM Studio, then choose **LM Studio (local)** in setup.
The default base URL is `http://localhost:1234/v1`. Enter the model name shown in
LM Studio.

## Secrets

Keys are stored in `~/.config/miku/secrets.env` with mode `0600`:

```text
# Miku assistant secrets. Keep this file private (chmod 600).
NVIDIA_API_KEY=...
```

`personal-assistant config` masks secrets. Settings objects mark key fields with
`repr=False`, so accidental `print(settings)` does not leak them.

Environment variables still work and take precedence over the secrets file.
This is useful for CI or temporary sessions.
