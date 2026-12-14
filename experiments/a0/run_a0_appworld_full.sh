#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/runs/a0}"
OUT="${RUN_ROOT}/appworld"
PYTHON="${APPWORLD_PYTHON:-python}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/hosts:${REPO_ROOT}/integration${PYTHONPATH:+:${PYTHONPATH}}"
export APPWORLD_ROOT="${APPWORLD_ROOT:?Set APPWORLD_ROOT to the AppWorld checkout}"

mkdir -p "${OUT}" "${RUN_ROOT}/role_snapshots"
cd "${REPO_ROOT}"

"${PYTHON}" -m experiments.a0.run_a0 \
  --benchmark appworld \
  --output "${OUT}" \
  --limit "${LIMIT:-0}"

"${PYTHON}" -m experiments.a0.extract_role_first_call_snapshots \
  --h0-root "${RUN_ROOT}" \
  --output-dir "${RUN_ROOT}/role_snapshots/appworld" \
  --benchmarks appworld
