#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

OUTPUT_FILENAME="${OUTPUT_FILENAME:-${ROOT_DIR}/demo/prediction.csv}"
GPU="${GPU:-}"

GPU_ARGS=()
if [[ -n "${GPU}" ]]; then
  GPU_ARGS+=(--gpu "${GPU}")
fi

python "${ROOT_DIR}/predict.py" \
  --fasta_filepath "${ROOT_DIR}/demo/input.fasta" \
  --feature_dir "${ROOT_DIR}/demo/features" \
  --checkpoint_filepath "${ROOT_DIR}/checkpoints/checkpoint.pth" \
  --tasks pHopt Topt Tm sol \
  --output_filename "${OUTPUT_FILENAME}" \
  "${GPU_ARGS[@]}" \
  "$@"
