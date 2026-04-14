#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

INPUT_PDB_DIR="${INPUT_PDB_DIR:-}"
OUTPUT_FEATURE_DIR="${OUTPUT_FEATURE_DIR:-}"
GPU="${GPU:-}"
DSSP_BINARY="${DSSP_BINARY:-}"
PROTTRANS_MODEL_NAME_OR_PATH="${PROTTRANS_MODEL_NAME_OR_PATH:-}"

DEFAULT_DSSP_BINARY="${ROOT_DIR}/tools/mkdssp"
DEFAULT_PROTTRANS_MODEL_DIR="${ROOT_DIR}/tools/ProtTrans/Prot-T5-XL-U50"

if [[ -z "${INPUT_PDB_DIR}" || -z "${OUTPUT_FEATURE_DIR}" ]]; then
  echo "Set INPUT_PDB_DIR and OUTPUT_FEATURE_DIR before running this script." >&2
  exit 1
fi

if [[ -z "${DSSP_BINARY}" && -x "${DEFAULT_DSSP_BINARY}" ]]; then
  DSSP_BINARY="${DEFAULT_DSSP_BINARY}"
fi

if [[ -z "${PROTTRANS_MODEL_NAME_OR_PATH}" && -d "${DEFAULT_PROTTRANS_MODEL_DIR}" ]]; then
  PROTTRANS_MODEL_NAME_OR_PATH="${DEFAULT_PROTTRANS_MODEL_DIR}"
fi

GPU_ARGS=()
if [[ -n "${GPU}" ]]; then
  GPU_ARGS+=(--gpu "${GPU}")
fi

TOOL_ARGS=()
if [[ -n "${DSSP_BINARY}" ]]; then
  TOOL_ARGS+=(--dssp_binary "${DSSP_BINARY}")
fi
if [[ -n "${PROTTRANS_MODEL_NAME_OR_PATH}" ]]; then
  TOOL_ARGS+=(--prottrans_model_name_or_path "${PROTTRANS_MODEL_NAME_OR_PATH}")
fi

python "${ROOT_DIR}/features/get_features.py" \
  --input_pdb_dir "${INPUT_PDB_DIR}" \
  --output_feature_dir "${OUTPUT_FEATURE_DIR}" \
  "${GPU_ARGS[@]}" \
  "${TOOL_ARGS[@]}" \
  "$@"
