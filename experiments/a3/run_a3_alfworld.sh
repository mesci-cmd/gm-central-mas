#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${ALFWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export ALFWORLD_CONFIG="${ALFWORLD_CONFIG:?Set ALFWORLD_CONFIG to base_config.yaml}"
export ALFWORLD_DATA="${ALFWORLD_DATA:?Set ALFWORLD_DATA to the ALFWorld data directory}"

cd "${REPO_ROOT}"
exec "${PYTHON}" -m experiments.a3.run_a3_alfworld \
  --selection-file "${SELECTION_FILE:?Set SELECTION_FILE}" \
  --rendered-memory-root "${RENDERED_MEMORY_ROOT:?Set RENDERED_MEMORY_ROOT}" \
  --output "${OUTPUT:?Set OUTPUT}" \
  --limit "${LIMIT:-0}" \
  --method A3_human_personalized \
  --resume
