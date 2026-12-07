#!/usr/bin/env bash
set -euo pipefail

# Hippocampus cross-platform installer for Linux & macOS.
# Discovers v3_core-*.whl and v3_hermes_plugin-*.whl dynamically,
# installs into the requested venv (or creates one via uv/python3),
# and runs `hippocampus doctor --static` without echoing credentials.

WHEEL_DIR=""
VENV_DIR=""
PROFILE="default"
SKIP_DOCTOR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel-dir)
      WHEEL_DIR="$2"; shift 2 ;;
    --venv)
      VENV_DIR="$2"; shift 2 ;;
    --profile)
      PROFILE="$2"; shift 2 ;;
    --skip-doctor)
      SKIP_DOCTOR=1; shift ;;
    -h|--help)
      cat <<'USAGE'
Usage: install.sh [--wheel-dir DIR] [--venv DIR] [--profile NAME] [--skip-doctor]
Installs v3-core and v3-hermes-plugin wheels on Linux/macOS.
USAGE
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${VENV_DIR}" ]]; then
  VENV_DIR="${HOME}/.v3-core/venv"
fi

if command -v uv >/dev/null 2>&1; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    uv venv --python 3.11 "${VENV_DIR}" >/dev/null 2>&1 || uv venv "${VENV_DIR}"
  fi
  PY_BIN="${VENV_DIR}/bin/python"
else
  if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 (>=3.10) or uv is required." >&2
    exit 1
  fi
  if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  PY_BIN="${VENV_DIR}/bin/python"
fi

CORE_WHEEL=""
PLUGIN_WHEEL=""
if [[ -n "${WHEEL_DIR}" ]]; then
  CORE_WHEEL="$(ls -1 "${WHEEL_DIR}"/v3_core-*.whl 2>/dev/null | head -n 1 || true)"
  PLUGIN_WHEEL="$(ls -1 "${WHEEL_DIR}"/v3_hermes_plugin-*.whl 2>/dev/null | head -n 1 || true)"
fi

if [[ -n "${CORE_WHEEL}" && -n "${PLUGIN_WHEEL}" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${PY_BIN}" "${CORE_WHEEL}" "${PLUGIN_WHEEL}"
  else
    "${PY_BIN}" -m pip install --upgrade "${CORE_WHEEL}" "${PLUGIN_WHEEL}"
  fi
elif [[ -d "${REPO_ROOT}/src/v3-core" && -d "${REPO_ROOT}/src/v3-hermes-plugin" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${PY_BIN}" "${REPO_ROOT}/src/v3-core" "${REPO_ROOT}/src/v3-hermes-plugin"
  else
    "${PY_BIN}" -m pip install "${REPO_ROOT}/src/v3-core" "${REPO_ROOT}/src/v3-hermes-plugin"
  fi
else
  echo "ERROR: could not find v3_core-*.whl / v3_hermes_plugin-*.whl or source tree." >&2
  exit 1
fi

echo "Installed v3-core & v3-hermes-plugin into ${VENV_DIR} (profile=${PROFILE})"
if [[ "${SKIP_DOCTOR}" -eq 0 ]]; then
  "${VENV_DIR}/bin/hippocampus" doctor --static || true
fi
