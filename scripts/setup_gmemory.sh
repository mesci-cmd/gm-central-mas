#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${GMEMORY_ROOT:-${REPO_ROOT}/third_party/GMemory}"
PINNED_COMMIT="7b581c51d993bd600df14691d101d7e601040cc6"

if [[ -d "${TARGET}/.git" ]]; then
  git -C "${TARGET}" fetch origin "${PINNED_COMMIT}"
else
  mkdir -p "$(dirname "${TARGET}")"
  git clone https://github.com/bingreeky/GMemory.git "${TARGET}"
fi
git -C "${TARGET}" checkout --detach "${PINNED_COMMIT}"
