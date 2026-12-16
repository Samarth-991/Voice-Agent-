# DeepAgent Realtime Voice

Voice conversation UI (reused from `hf-realtime-voice`) backed by our own
agentic harness: a FastAPI server that speaks the **OpenAI Realtime GA**
WebSocket protocol, so the browser client works unchanged, and runs the
pipeline server-side:

`mic → VAD → STT → DeepAgent (Ollama or Azure OpenAI + web tools + research subagent) → TTS → speaker`

## Setup

The whole environment (Python 3.11, Node.js for the web bundle, and every
package in `requirements*.txt`) is defined in `environment.yaml`. You need
conda (Miniconda or Miniforge), plus a local [Ollama](https://ollama.com)
server for the default LLM.

#### Note 
Faster Wisper uses Cuda12

```
pip install nvidia-cublas-cu12

export LD_LIBRARY_PATH=$(python3 -c 'import nvidia.cublas.lib, os; print(os.path.dirname(nvidia.cublas.lib.__file__))'):$LD_LIBRARY_PATH
```

```bash
bash scripts/setup_env.sh   # create/update the "voice-agent" conda env from environment.yaml + fetch the web bundle
ollama pull llama3.1:8b     # default LLM (LLM_PROVIDER=ollama)
bash scripts/run.sh         # serves http://0.0.0.0:7860
```

The same env by hand:

```bash
conda env create -f environment.yaml      # first time
conda env update -f environment.yaml --prune   # after editing requirements*.txt
conda activate voice-agent
bash scripts/setup_web.sh
```

The scripts find the env whether or not it is activated. Open
<http://localhost:7860> (mic access requires localhost or HTTPS; on a remote
machine, forward port **7860**). Optional settings go in `.env`; set
`DRA_CONDA_ENV` there to use a differently named env, or `DRA_PYTHON` to use
another interpreter.

| Env | Default | What |
|-----|---------|------|
| `VAD` | `silero` | Turn detection (`silero` on CPU, or `energy` = loudness only) |
| `STT` | `faster-whisper` | Transcription (`faster-whisper` on the GPU, or `mock`) |
| `STT_MODEL` | `distil-large-v3` | faster-whisper model (English only; downloads ~1.5 GB on first start) |
| `STT_LANGUAGE` | `en` | Forced transcription language; empty = use the UI's language choice |
| `STT_DEVICE` / `STT_COMPUTE_TYPE` | `auto` / `auto` | Whisper placement (GPU + float16 if a GPU is visible, else CPU + int8) |
| `RESPONDER` | `deepagent` | Reply engine (`deepagent` = Deep Agent + web search, or `mock` echo) |
| `LLM_PROVIDER` | `ollama` | Deep Agent model: `ollama` (local server) or `azure` (`llm_service.py`) |
| `OLLAMA_MODEL` / `OLLAMA_BASE_URL` | `llama3.1:8b` / `http://localhost:11434` | Ollama model (must support tool calling) and server |
| `LLM_SERVICE_PATH` | `./llm_service.py` | `LLM_PROVIDER=azure` only: helper exposing `build_azure_llm()` (reads `AZURE_OPENAI_*` env) |
| `SEARCH_MAX_RESULTS` / `SEARCH_TIMEOUT_S` | `5` / `10` | DuckDuckGo search tool |
| `FETCH_TIMEOUT_S` / `FETCH_MAX_CHARS` | `8` / `6000` | `fetch_page` tool |
| `FETCH_USE_ENV_PROXY` | `0` | Route `fetch_page` through `http(s)_proxy` (the compute's proxy refuses general sites) |
| `AGENT_RECURSION_LIMIT` | `25` | Max agent graph steps per reply |
| `DOCUMENT_MAX_MB` / `DOCUMENT_EXCERPT_CHARS` | `3` / `6000` | Attached PDF/DOCX size limit; most document text one `read_document` call returns |
| `MEMORY` | `persistent` | `persistent` (per browser, survives reconnects) or `connection` |
| `MEMORY_DB` / `MEMORY_TTL_H` / `MEMORY_MAX_ITEMS` | `~/.local/share/deepagent-rtv/conversations.sqlite3` / `24` / `60` | Memory store |
| `TTS` | `kokoro` | Speech engine (`kokoro` = Kokoro-82M on the GPU, or `mock` = soft tones per word) |
| `TTS_DEVICE` / `TTS_SPEED` | `auto` / `1.0` | Kokoro placement and speaking rate |
| `STARTUP_GREETING` | built-in prompt | Hidden prompt for the opening greeting; empty disables it |
| `REALTIME_URL` | `/v1/realtime` | WebSocket URL handed to the browser |

Turn detection uses the session's `turn_detection` (threshold 0.5, 300 ms
prefix padding, **600 ms** end-of-turn silence, 200 ms minimum speech).
Speaking over the assistant cancels its reply (barge-in).

## The agent

`app/agent/responder.py` builds a LangChain **Deep Agent** on the model from
`app/agent/llm.py` (Ollama or Azure OpenAI):

- **Tools:** `web_search` (DuckDuckGo) and `fetch_page` (reads a page's main
  text with trafilatura). `fetch_page` only reaches public internet addresses —
  every hop, including redirects, is resolved and checked — because pages can
  carry prompt injections and this compute exposes credential endpoints on
  loopback/link-local addresses. Tools never raise: failures come back to the
  model as text.
- **Documents:** `read_document`, added only while a document is attached (see
  [Attached documents](#attached-documents)).
- **Planning:** `write_todos` (LangChain `TodoListMiddleware`; deepagents 0.7
  no longer adds it by default), prompted for genuinely multi-step requests only.
- **Research subagent:** `researcher` (via the `task` tool) with the two web
  tools and a four-call budget, for comparisons and in-depth questions. The
  virtual-filesystem tools and the general-purpose subagent are hidden by a
  harness profile (`VOICE_PROFILE`).
- **Streaming:** the main agent's tokens stream into sentence-level TTS while
  the agent keeps running (the responder runs in its own task). Subagent
  tokens are never spoken.
- **Acknowledgement:** when the agent starts a tool call without saying
  anything, a short line is spoken first ("Let me look that up.", "Let me
  research that, it may take a moment.", …), then the answer. If a reply
  fails, "Sorry, I ran into a problem answering that." is spoken.
- **Tool activity** is sent as `mcp_call` items (server-executed tools in the
  Realtime protocol) and shown as tool rows in the chat history.
- **Direct answers first** (`AGENT_MODE=lite`, the Ollama default): small
  models like llama3.1:8b call a tool on almost every turn once tools are
  bound, so each turn first asks the model *without* tools. It answers from
  its own knowledge (greetings, small talk, well-known facts), or replies
  `LOOKUP` when it needs live information, a fact it doesn't know, or the
  attached document; only then does the tool-calling agent run.
- **Opening greeting:** answered without tools, and the hidden
  `STARTUP_GREETING` prompt is left out of later turns' history (otherwise
  the model treats it as a request and searches for "brief spontaneous
  greeting").

The system prompt asks for short, plain spoken sentences; the UI's
Instructions setting is appended. Typical timings with llama3.1:8b: small
talk and general knowledge ~0.3–1 s; first words of a search answer ~1 s,
full answer ~4–6 s; researched answers ~15–20 s.

## Memory

Each turn replays the conversation items (what you actually heard after
barge-in, plus earlier tool calls and results) as the agent's messages. With
`MEMORY=persistent` those items are also saved per browser (a `dra_client`
cookie, sent with the WebSocket handshake) for `MEMORY_TTL_H` hours, so the
assistant remembers you across reconnects and Restart. Only transcripts and
tool results are stored (never audio); the hidden startup-greeting prompt is
skipped. **Settings → Forget our conversation** (`DELETE /api/memory`) clears
both the stored memory and the live session's history, and drops the attached
document.

## Attached documents

The paperclip button under End (shown during a call) attaches one PDF or DOCX
of up to `DOCUMENT_MAX_MB` (3 MB). The browser checks the type and size, then
posts the raw file to `POST /api/document?name=<file>`; the server checks again
(extension, content signature, size, DOCX zip size), converts it to Markdown
with [MarkItDown](https://github.com/microsoft/markitdown) (`app/documents.py`),
and keeps it in memory for that browser, also across reconnects. A new
document replaces the previous one.

Once the conversation is quiet (no reply playing, nobody speaking), the
assistant says "Your PDF document, …, is ready. You can ask me anything about
it." From then on the agent has a `read_document(query)` tool and one extra
prompt line naming the document. The tool returns the whole text if it fits in
`DOCUMENT_EXCERPT_CHARS`, otherwise the passages that best match the query.
Nothing else changes: web search and general questions work as before, in the
same conversation. Scanned (image-only) PDFs have no text and are rejected.

## Voices

Replies are spoken by Kokoro-82M (24 kHz, ~0.1 s per sentence on the T4),
synthesized sentence by sentence. The Settings voice list keeps the original
names, mapped to similar Kokoro English voices (`app/pipeline/tts.py`):

| UI | Kokoro | UI | Kokoro | UI | Kokoro |
|----|--------|----|--------|----|--------|
| Aiden | am_michael | Ono_Anna | af_bella | Uncle_Fu | bm_george |
| Ryan | am_fenrir | Serena | af_heart | Vivian | bf_emma |
| Dylan | am_puck | Sohee | af_nicole | | |
| Eric | am_eric | | | | |

All mapped voices are warmed up at startup (~16 s total server start).
`transformers` is pinned `<5` because 5.x needs torch ≥ 2.6, and this GPU
driver (CUDA 12.2) runs the cu121 torch 2.5.1 build.

## Layout

| Path | Role |
|------|------|
| `app/server.py` | FastAPI app: `/v1/realtime` WebSocket, `/api/config`, `/api/memory`, `/api/document`, client cookie, static `web/` |
| `app/documents.py` | Attached PDF/DOCX: upload checks, MarkItDown conversion, passage search for `read_document` |
| `app/realtime/session.py` | One conversation: protocol state machine, response lifecycle, cancel/truncate |
| `app/realtime/events.py` | Server event builders (shapes match `openai` types **and** the SDK's zod schemas) |
| `app/realtime/memory.py` | `ConversationStore`: per-browser SQLite memory with TTL |
| `app/agent/` | `responder.py` (Deep Agent, planning, researcher), `tools.py` (`web_search`, `fetch_page`, `read_document`), `llm.py` (loads `llm_service.py`) |
| `app/pipeline/base.py` | Pluggable engine interfaces (`VADStream`, `STT`, `Responder`, `TTS`) + `TurnContext` |
| `app/pipeline/vad.py` | Hysteresis turn detector; `SileroVAD` (ONNX, CPU) and `EnergyVAD` |
| `app/pipeline/stt.py` | `FasterWhisperSTT` (GPU fp16, hallucination filter) |
| `app/pipeline/tts.py` | `KokoroTTS` (GPU, UI voice-name mapping) |
| `app/pipeline/mock.py` | Mock responder/STT + tone TTS for protocol testing |
| `web/` | Browser UI adapted from `hf-realtime-voice`: rebranded header/About/footer; relative `/v1/realtime` URL support; server-side tool rows from `mcp_call` items; browser-side tools (Serper search, webcam) disabled (`CLIENT_TOOLS` in `main.js`); "Forget our conversation" in Settings |
| `tests/` | Protocol tests (`pytest`) + SDK schema / end-to-end checks |

One conversation at a time: a new connection replaces the active one.

## Tests

With the env activated (`conda activate voice-agent`):

```bash
python -m pytest tests -q     # protocol (mock engines)
ENGINE_TESTS=1 python -m pytest tests/test_speech_engines.py tests/test_tts.py -s
AGENT_TESTS=1 python -m pytest tests/test_agent.py tests/test_tools.py -s
# With the server running: drive it with the real browser SDK from Node
node --experimental-websocket tests/sdk_e2e.mjs \
  .cache/web-node/node_modules/@openai/agents-realtime/dist
```

The SDK silently downgrades any event that fails its zod schema to "generic"
(no audio, no response sequencing, no tool calls), so the tests validate every
emitted event against those schemas, not just the `openai` Python types.

## Progress

- [x] Scaffold + reused frontend
- [x] Realtime GA WebSocket skeleton (mock pipeline)
- [x] VAD (silero)
- [x] STT (faster-whisper)
- [x] TTS (Kokoro)
- [x] DeepAgent (Azure OpenAI + DuckDuckGo), tool rows in chat
- [x] `fetch_page` tool, token streaming, planning + research subagent
- [x] Persistent memory across reconnects, UI rebrand
- [x] Attached PDF/DOCX documents (`read_document` tool)
- [ ] Camera tool (agent asks the browser for a webcam frame)
