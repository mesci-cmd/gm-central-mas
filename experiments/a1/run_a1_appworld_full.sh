#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/runs/a1_appworld}"
PYTHON="${APPWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export APPWORLD_ROOT="${APPWORLD_ROOT:?Set APPWORLD_ROOT to the AppWorld checkout}"

mkdir -p "${RUN_ROOT}"
cd "${REPO_ROOT}"

"${PYTHON}" -m experiments.a1.run_a1_appworld \
  --binding "${A1_BINDING:?Set A1_BINDING to the prepared A1 binding JSON}" \
  --output "${RUN_ROOT}/execution" \
  --a0-config "${A0_CONFIG:?Set A0_CONFIG to A0 appworld config.json}" \
  --limit "${LIMIT:-0}" \
  --resume
