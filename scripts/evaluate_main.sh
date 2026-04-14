#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FEATURE_DIR="${FEATURE_DIR:-}"
CHECKPOINT_FILEPATH="${CHECKPOINT_FILEPATH:-${ROOT_DIR}/checkpoints/checkpoint.pth}"
OUTPUT_FILENAME="${OUTPUT_FILENAME:-${ROOT_DIR}/outputs/evaluate_main.csv}"
GPU="${GPU:-}"

if [[ -z "${FEATURE_DIR}" ]]; then
  echo "Set FEATURE_DIR to the main-task feature directory before running this script." >&2
  exit 1
fi

GPU_ARGS=()
if [[ -n "${GPU}" ]]; then
  GPU_ARGS+=(--gpu "${GPU}")
fi

python "${ROOT_DIR}/evaluate.py" \
  --feature_dir "${FEATURE_DIR}" \
  --checkpoint_filepath "${CHECKPOINT_FILEPATH}" \
  --output_filename "${OUTPUT_FILENAME}" \
  "${GPU_ARGS[@]}" \
  "$@"
