#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FEATURE_DIR="${FEATURE_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs}"
PRETRAINED_CHECKPOINT_FILEPATH="${PRETRAINED_CHECKPOINT_FILEPATH:-${ROOT_DIR}/checkpoints/checkpoint_pretraining.pth}"
UNIT_LR="${UNIT_LR:-1e-5}"
HEAD_LR="${HEAD_LR:-1e-4}"
GPU="${GPU:-}"

if [[ -z "${FEATURE_DIR}" ]]; then
  echo "Set FEATURE_DIR to the main-task feature directory before running this script." >&2
  exit 1
fi

GPU_ARGS=()
if [[ -n "${GPU}" ]]; then
  GPU_ARGS+=(--gpu "${GPU}")
fi

python "${ROOT_DIR}/train.py" \
  --feature_dir "${FEATURE_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --pretrained_checkpoint_filepath "${PRETRAINED_CHECKPOINT_FILEPATH}" \
  --unit_lr "${UNIT_LR}" \
  --head_lr "${HEAD_LR}" \
  "${GPU_ARGS[@]}" \
  "$@"
