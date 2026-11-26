# Architecture

Miku is split into four layers:

1. **Voice I/O** — microphone capture, wake word, VAD, STT, and TTS.
2. **Agent** — a LangGraph state machine that alternates between an LLM and tools.
3. **Tools** — files, web, image/PDF OCR, and long-term memory.
4. **Configuration and persistence** — provider settings, secrets, checkpoints,
   memory, and downloaded models.

```mermaid
flowchart TB
    subgraph Voice
        Mic[PyAudio input] --> WW[LiveKit wake word]
        WW --> VAD[Silero VAD]
        VAD --> STT[Whisper STT]
        STT --> Agent
        Agent --> TTS[Piper TTS]
        TTS --> Spk[PyAudio output]
    end

    subgraph Agent
        Agent[LangGraph StateGraph]
        Agent --> ModelNode[model node]
        Agent --> ToolNode[tool node]
        Agent --> OCRNode[ocr node]
    end

    subgraph Tools
        ToolNode --> Files[file tools]
        ToolNode --> Web[web tools]
        ToolNode --> Mem[memory tools]
        ToolNode --> Pages[image / PDF pages]
        Pages --> OCRNode
    end

    subgraph Storage
        Checkpoints[(checkpoints.db)]
        Memory[(memory.db)]
        Models[(models/)]
    end

    Agent <--> Checkpoints
    Mem <--> Memory
    STT -. reads .-> Models
    TTS -. reads .-> Models
    WW -. reads .-> Models
```

## Voice loop

`personal_assistant/loop.py` owns the always-listening loop.

- **Idle**: audio frames are fed to the wake-word model. A short rolling buffer
  keeps the audio immediately before the wake word so the first syllable is not
  lost.
- **Awake**: Silero VAD detects speech. A silence run finalizes the utterance.
- **Transcribe**: Whisper converts raw 16-bit PCM to text.
- **Reason**: the agent graph is invoked with a named thread.
- **Speak**: Piper synthesizes each sentence; playback runs in a thread while the
  microphone is monitored for barge-in.
- **Follow-up**: after a response, the assistant stays awake for a short window.
  Questions and confirmations get a longer window.

The loop can be started with a named or fresh session:

```bash
personal-assistant voice --session planning
personal-assistant voice --new-session
```

## Agent graph

The graph is defined in `personal_assistant/agent/graph.py`.

```mermaid
stateDiagram-v2
    [*] --> model
    model --> tools: tool_calls
    model --> [*]: final answer
    tools --> ocr: image/PDF pages
    tools --> model: text tool result
    ocr --> ocr: more pages
    ocr --> model: all pages done
```

`MessagesState` carries:

| Field | Purpose |
| --- | --- |
| `messages` | LangChain message history |
| `llm_calls` | Loop guard (`MAX_TOOL_ITERATIONS`) |
| `awaiting_reply` | Whether the assistant asked a question |
| `ocr_pages` | Temporary page file paths |
| `ocr_temp_dir` | Temporary directory to remove after OCR |
| `pdf_pages` | Legacy in-state base64 pages (backwards compatible) |
| `current_page_idx` | Page cursor |
| `ocr_results` | Accumulated page text |

The model node is lazy: it builds and caches the chat model on first use, so
importing the package never requires a provider key.

## OCR pipeline

1. `image_to_ocr` or `pdf_to_ocr` returns a list of base64 PNG pages.
2. `tool_node` writes those pages to a temporary directory and stores only the
   file paths in state. The tool message says “Loaded N page(s) for OCR.”
3. `ocr_node` reads one page, base64-encodes it for the vision model, deletes the
   page file, and accumulates cleaned text.
4. After the last page, the temporary directory is removed and the combined text
   is sent back to the model as a user message.

This avoids storing large base64 blobs in every LangGraph checkpoint.

PDFs with at least 200 characters of extractable text and no image-heavy pages
are read directly with PyMuPDF instead of OCR.

## Checkpoints and sessions

`SqliteSaver` stores graph checkpoints in:

```text
~/.local/share/miku/checkpoints.db   # Linux
```

The connection uses WAL mode, `synchronous=NORMAL`, and a busy timeout. The
checkpointer is initialized at import time, and the session helpers use a
separate connection so CLI inspection does not interfere with graph writes.

```bash
personal-assistant sessions list
personal-assistant sessions clear miku_text_session
personal-assistant sessions clear --all
```

The default thread IDs are `miku_text_session` and `miku_voice_session`.
`--new-session` creates a timestamped thread; `--session NAME` resumes a named
thread.

## Long-term memory

`personal_assistant/tools/memory_tool.py` uses SQLite in
`~/.local/share/miku/memory.db`.

- `memories` table: id, content, tags, created_at, updated_at.
- `memories_fts` FTS5 table with insert/update/delete triggers.
- Search uses FTS5 ranking when available and falls back to `LIKE`.
- Exact duplicate content is not inserted twice; the existing row is touched.
- Timestamps are stored in UTC.

```bash
personal-assistant memory list
personal-assistant memory search mango
personal-assistant memory add "User's favorite fruit is mango" --tags food
personal-assistant memory delete --id 3
```

## Configuration and data

`personal_assistant/config.py` is the single source of truth.

- Non-secret settings: `~/.config/miku/config.json`
- Secrets: `~/.config/miku/secrets.env` (mode `0600`)
- Runtime state: `~/.local/share/miku/`
- Downloaded models: `~/.local/share/miku/models/`

Overrides:

```bash
export MIKU_CONFIG_DIR=/custom/config
export MIKU_DATA_DIR=/custom/data
```

Legacy in-repo `data/*.db` files are copied into the new data directory once, so
existing memories and conversations are preserved. The bundled wake-word model
lives in `src/personal_assistant/assets/models/` and is included in the wheel.

## Provider layer

`personal_assistant/providers.py` defines a frozen `Provider` dataclass and a
registry. `personal_assistant/agent/llm.py` builds the correct LangChain model:

- `kind="openai"` → `ChatOpenAI`
- `kind="anthropic"` → `ChatAnthropic`
- `kind="ollama"` → `ChatOllama`

Provider resolution prefers explicit settings, then `config.json`, then
environment/secrets, then provider defaults. See [providers.md](providers.md).

## Packaging

The package layout is:

```text
src/personal_assistant/
  agent/ tools/ stt/ tts/ vad/ wakeword/ assets/
```

`uv build` produces a wheel that includes every subpackage and the bundled wake
word. Whisper and Piper models are intentionally not bundled; use
`personal-assistant download-models` to fetch and verify them.
