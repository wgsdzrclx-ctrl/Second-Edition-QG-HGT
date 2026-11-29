#!/usr/bin/env bash
# Use the project environment and configure deterministic CUDA linear algebra.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  echo "Missing .venv/bin/python; see docs/local_environment.md." >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  echo "Usage: bash run_local.sh <python script or -m module> [arguments...]"
  exit 0
fi
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${PROJECT_DIR}/.matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${PROJECT_DIR}/.venv/cache/numba}"
mkdir -p "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}"
cd "${PROJECT_DIR}"
exec "${PROJECT_DIR}/.venv/bin/python" "$@"
