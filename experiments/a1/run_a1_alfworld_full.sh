#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/runs/a1_alfworld}"
PYTHON="${ALFWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export ALFWORLD_CONFIG="${ALFWORLD_CONFIG:?Set ALFWORLD_CONFIG to base_config.yaml}"
export ALFWORLD_DATA="${ALFWORLD_DATA:?Set ALFWORLD_DATA to the ALFWorld data directory}"

mkdir -p "${RUN_ROOT}"
cd "${REPO_ROOT}"

"${PYTHON}" -m experiments.a1.run_a1_alfworld \
  --binding "${A1_BINDING:?Set A1_BINDING to the prepared A1 binding JSON}" \
  --output "${RUN_ROOT}/execution" \
  --a0-config "${A0_CONFIG:?Set A0_CONFIG to A0 alfworld config.json}" \
  --limit "${LIMIT:-0}" \
  --resume
