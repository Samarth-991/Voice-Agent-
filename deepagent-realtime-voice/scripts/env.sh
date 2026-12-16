# Sourced by the setup/run scripts. Every path is derived from this file's
# location, so the project works from any directory and any checkout path.
# Override any variable below by exporting it (or putting it in .env).

DRA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DRA_ROOT

# Load .env first so it can override the defaults below.
if [ -f "$DRA_ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$DRA_ROOT/.env"
  set +a
fi

export DRA_CACHE="${DRA_CACHE:-$DRA_ROOT/.cache}"
export DRA_ENV_FILE="${DRA_ENV_FILE:-$DRA_ROOT/environment.yaml}"
# Conda env built from environment.yaml (defaults to the file's `name:`).
DRA_CONDA_ENV="${DRA_CONDA_ENV:-$(sed -n 's/^name:[[:space:]]*//p' "$DRA_ENV_FILE" 2>/dev/null | head -n 1)}"
export DRA_CONDA_ENV="${DRA_CONDA_ENV:-voice-agent}"

# Prints the conda executable, or nothing.
_dra_conda_exe() {
  local exe
  for exe in "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null)" "$HOME/miniconda3/bin/conda" \
             "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda" "/opt/conda/bin/conda"; do
    [ -n "$exe" ] && [ -x "$exe" ] && { echo "$exe"; return; }
  done
  return 0
}

# Prints the prefix of the conda env named $1, or nothing.
_dra_conda_prefix() {
  local base exe
  if [ -n "${CONDA_PREFIX:-}" ] && [ "$(basename "$CONDA_PREFIX")" = "$1" ]; then
    echo "$CONDA_PREFIX"; return
  fi
  exe="$(_dra_conda_exe)"
  [ -n "$exe" ] && base="$(dirname "$(dirname "$exe")")"
  for dir in ${base:+"$base/envs/$1"} "$HOME/miniconda3/envs/$1" "$HOME/anaconda3/envs/$1" \
             "$HOME/miniforge3/envs/$1" "/opt/conda/envs/$1"; do
    [ -x "$dir/bin/python" ] && { echo "$dir"; return; }
  done
  return 0
}

# Interpreter that runs the app: DRA_PYTHON if set, else the conda env's python
# (found whether or not the env is activated). Empty if neither exists yet.
if [ -z "${DRA_PYTHON:-}" ]; then
  _prefix="$(_dra_conda_prefix "$DRA_CONDA_ENV")"
  DRA_PYTHON="${_prefix:+$_prefix/bin/python}"
  unset _prefix
fi
export DRA_PYTHON

# Same effect as activating the env: its tools (python, npm) come first.
if [ -n "$DRA_PYTHON" ]; then
  PATH="$(dirname "$DRA_PYTHON"):$PATH"
  export PATH
fi
