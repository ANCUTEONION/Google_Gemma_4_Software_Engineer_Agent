#!/usr/bin/env bash
set -euo pipefail

# One-click multi-GPU DDP launcher for E05 v2 Pure-Native LoRA (A: alpha=8, B: alpha=16).
# Usage:
#   E05_TRAIN_MODEL_DIR=/path/to/gemma-4-31B-it-qat-q4_0-unquantized \
#   E05_V2_OUTPUT_ROOT=/path/to/runs \
#   NPROC_PER_NODE=4 \
#   bash scripts/run_train_ddp.sh A   # or B, or ALL

TARGET="${1:-ALL}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export E05_TRAIN_MODEL_DIR="${E05_TRAIN_MODEL_DIR:-/data/models/gemma-4-31B-it-qat-q4_0-unquantized}"
export E05_V2_DATA_DIR="${E05_V2_DATA_DIR:-${ROOT_DIR}/data}"
OUTPUT_ROOT="${E05_V2_OUTPUT_ROOT:-${ROOT_DIR}/runs}"
NPROC="${NPROC_PER_NODE:-4}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "${E05_TRAIN_MODEL_DIR}" ]]; then
  echo "[ERROR] Training base model directory not found: ${E05_TRAIN_MODEL_DIR}" >&2
  echo "Set E05_TRAIN_MODEL_DIR=/path/to/gemma-4-31B-it-qat-q4_0-unquantized" >&2
  exit 1
fi

echo "[INFO] Verifying prepared v2 dataset integrity..."
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -c "
from pathlib import Path
from e05_v2.training import read_v2_dataset
tr, va, h = read_v2_dataset(Path('${E05_V2_DATA_DIR}'), True)
print(f'[OK] Dataset verified: train={len(tr)}, val={len(va)}, train_sha256={h[\"train_sha256\"][:16]}...')
"

run_one() {
  local label="$1"
  local cfg="$2"
  local out="${OUTPUT_ROOT}/${label}"
  mkdir -p "${out}"
  echo "[INFO] Starting ${label} (${cfg}) on ${NPROC} GPUs (DDP) -> ${out}"
  E05_V2_OUTPUT_DIR="${out}" PYTHONPATH="${ROOT_DIR}/src" \
    "${PYTHON_BIN}" -m torch.distributed.run \
      --standalone --nnodes=1 --nproc_per_node="${NPROC}" \
      --module e05_v2.training \
      --config "${cfg}" \
      --backend ddp \
      2>&1 | tee "${out}/train.log"
  echo "[DONE] ${label} finished. Receipt: ${out}/receipt.json"
}

case "${TARGET}" in
  A|a)
    run_one "A_alpha8" "configs/train_v2_A_alpha8.yaml"
    ;;
  B|b)
    run_one "B_alpha16" "configs/train_v2_B_alpha16.yaml"
    ;;
  ALL|all)
    run_one "A_alpha8" "configs/train_v2_A_alpha8.yaml"
    run_one "B_alpha16" "configs/train_v2_B_alpha16.yaml"
    ;;
  *)
    echo "Usage: bash scripts/run_train_ddp.sh [A|B|ALL]" >&2
    exit 2
    ;;
esac
