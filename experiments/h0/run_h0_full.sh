#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/runs/h0}"
APPWORLD_PYTHON="${APPWORLD_PYTHON:-python}"
ALFWORLD_PYTHON="${ALFWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export APPWORLD_ROOT="${APPWORLD_ROOT:?Set APPWORLD_ROOT to the AppWorld checkout}"
export ALFWORLD_CONFIG="${ALFWORLD_CONFIG:?Set ALFWORLD_CONFIG to base_config.yaml}"
export ALFWORLD_DATA="${ALFWORLD_DATA:?Set ALFWORLD_DATA to the ALFWorld data directory}"
export ALFWORLD_TRAIN_ROOT="${ALFWORLD_TRAIN_ROOT:?Set ALFWORLD_TRAIN_ROOT to the ALFWorld train split}"

mkdir -p "${RUN_ROOT}/appworld" "${RUN_ROOT}/alfworld"
cd "${REPO_ROOT}"

"${APPWORLD_PYTHON}" -m experiments.h0.run_h0 \
  --benchmark appworld \
  --output "${RUN_ROOT}/appworld" \
  --limit "${LIMIT:-0}"

"${ALFWORLD_PYTHON}" -m experiments.h0.run_h0 \
  --benchmark alfworld \
  --output "${RUN_ROOT}/alfworld" \
  --limit "${LIMIT:-0}"
