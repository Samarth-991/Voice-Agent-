#!/usr/bin/env bash
# Create the conda env from environment.yaml (or update it to match the file),
# then fetch the web bundle. Safe to rerun.
set -euo pipefail

# shellcheck source=env.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

CONDA="$(_dra_conda_exe)"
if [ -z "$CONDA" ]; then
  echo "error: conda not found; install Miniconda or Miniforge first" >&2
  exit 1
fi

if [ -n "$(_dra_conda_prefix "$DRA_CONDA_ENV")" ]; then
  echo "Updating conda env '$DRA_CONDA_ENV' from $DRA_ENV_FILE"
  "$CONDA" env update -n "$DRA_CONDA_ENV" -f "$DRA_ENV_FILE" --prune
else
  echo "Creating conda env '$DRA_CONDA_ENV' from $DRA_ENV_FILE"
  "$CONDA" env create -n "$DRA_CONDA_ENV" -f "$DRA_ENV_FILE"
fi

# Pick up the env's python and npm.
unset DRA_PYTHON
# shellcheck source=env.sh
source "$DRA_ROOT/scripts/env.sh"

if [ ! -f "$DRA_ROOT/web/vendor/openai-realtime-agents.umd.js" ]; then
  bash "$DRA_ROOT/scripts/setup_web.sh"
fi

echo "Done. Start with: bash scripts/run.sh"
