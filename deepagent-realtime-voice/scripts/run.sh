#!/usr/bin/env bash
# Start the server, then open http://localhost:7860 (mic access requires
# localhost or HTTPS). Works from any directory: bash path/to/scripts/run.sh
set -euo pipefail

# shellcheck source=env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

if [ -z "$DRA_PYTHON" ] || [ ! -x "$DRA_PYTHON" ]; then
  echo "error: conda env '$DRA_CONDA_ENV' not found. Create it from environment.yaml with:" >&2
  echo "       bash scripts/setup_env.sh   (or set DRA_PYTHON=/path/to/python)" >&2
  exit 1
fi
missing="$("$DRA_PYTHON" - <<'EOF'
import importlib.util

def missing(mod):
    try:
        return importlib.util.find_spec(mod) is None
    except ModuleNotFoundError:
        return True

mods = ["fastapi", "uvicorn", "numpy", "deepagents", "langchain_ollama", "langchain_openai", "azure.identity",
        "ddgs", "trafilatura", "torch", "silero_vad", "faster_whisper", "scipy", "kokoro"]
print(" ".join(m for m in mods if missing(m)))
EOF
)"
if [ -n "$missing" ]; then
  echo "error: $DRA_PYTHON is missing: $missing" >&2
  echo "       Sync the env with environment.yaml: bash scripts/setup_env.sh" >&2
  exit 1
fi
if [ ! -f "$DRA_ROOT/web/vendor/openai-realtime-agents.umd.js" ]; then
  echo "error: web bundle missing. Fetch it with: bash scripts/setup_web.sh" >&2
  exit 1
fi

echo "Python: $DRA_PYTHON"
cd "$DRA_ROOT"
exec "$DRA_PYTHON" -m uvicorn app.server:app \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-7860}" "$@"
