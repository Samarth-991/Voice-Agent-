#!/usr/bin/env bash
# Install the exact npm-pinned OpenAI Agents SDK and copy its browser bundle
# into web/vendor/. node_modules lives in the cache dir (symlinks don't work on
# some network/Windows mounts); tests also read the SDK's event schemas from there.
set -euo pipefail

# shellcheck source=env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
WEB_NODE="$DRA_CACHE/web-node"

command -v npm >/dev/null 2>&1 || {
  echo "error: npm not found; create the conda env first (bash scripts/setup_env.sh)" >&2
  exit 1
}

mkdir -p "$WEB_NODE"
cp "$DRA_ROOT/web/package.json" "$DRA_ROOT/web/package-lock.json" "$WEB_NODE/"
if [ -f "$DRA_ROOT/web/.npmrc" ]; then
  cp "$DRA_ROOT/web/.npmrc" "$WEB_NODE/"
fi
# The lockfile's tarball URLs point at a private Hugging Face npm mirror; fetch
# them from the configured registry instead (integrity hashes still apply).
(cd "$WEB_NODE" && npm ci --omit=dev --no-audit --no-fund --replace-registry-host=always)

mkdir -p "$DRA_ROOT/web/vendor"
cp "$WEB_NODE/node_modules/@openai/agents-realtime/dist/bundle/openai-realtime-agents.umd.js" \
   "$DRA_ROOT/web/vendor/openai-realtime-agents.umd.js"
echo "Bundle installed at web/vendor/openai-realtime-agents.umd.js"
