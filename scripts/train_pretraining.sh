#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FEATURE_DIR="${FEATURE_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs}"
GPU="${GPU:-}"

if [[ -z "${FEATURE_DIR}" ]]; then
  echo "Set FEATURE_DIR to the pretraining feature directory before running this script." >&2
  exit 1
fi

GPU_ARGS=()
if [[ -n "${GPU}" ]]; then
  GPU_ARGS+=(--gpu "${GPU}")
fi

python "${ROOT_DIR}/train.py" \
  --pretraining \
  --feature_dir "${FEATURE_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  "${GPU_ARGS[@]}" \
  "$@"
