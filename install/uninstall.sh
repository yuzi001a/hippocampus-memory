#!/usr/bin/env bash
set -euo pipefail

# Hippocampus POSIX uninstaller for Linux & macOS.
# Removes v3-hermes-plugin and v3-core from the target venv without
# deleting user profile data or PostgreSQL databases.

VENV_DIR="${HOME}/.v3-core/venv"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      VENV_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: uninstall.sh [--venv DIR]"
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2 ;;
  esac
done

PY_BIN="${VENV_DIR}/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Nothing to uninstall: ${PY_BIN} not found."
  exit 0
fi

if command -v uv >/dev/null 2>&1; then
  uv pip uninstall --python "${PY_BIN}" v3-hermes-plugin v3-core || true
else
  "${PY_BIN}" -m pip uninstall -y v3-hermes-plugin v3-core || true
fi

echo "Uninstalled v3-hermes-plugin and v3-core from ${VENV_DIR} (data preserved)."
