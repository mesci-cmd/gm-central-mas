#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${APPWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export APPWORLD_ROOT="${APPWORLD_ROOT:?Set APPWORLD_ROOT to the AppWorld checkout}"

cd "${REPO_ROOT}"
exec "${PYTHON}" -m experiments.a3.run_a3_appworld \
  --selection-file "${SELECTION_FILE:?Set SELECTION_FILE}" \
  --rendered-memory-root "${RENDERED_MEMORY_ROOT:?Set RENDERED_MEMORY_ROOT}" \
  --output "${OUTPUT:?Set OUTPUT}" \
  --limit "${LIMIT:-0}" \
  --method A3_human_personalized \
  --resume
