#!/usr/bin/env bash
set -euo pipefail

kit_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${REPO_DIR:?Set REPO_DIR to the official DINOv2 checkout}"

DEMO_ROOT="${DEMO_ROOT:-${kit_dir}/work/demo_images}"
MANIFEST="${MANIFEST:-${kit_dir}/work/demo_manifest.npy}"
OUTPUT_DIR="${OUTPUT_DIR:-${kit_dir}/work/smoke_output}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python "$kit_dir/install_custom_dataset.py" --repo "$REPO_DIR" --check

if [[ ! -f "$MANIFEST" ]]; then
  python "$kit_dir/scripts/make_demo_dataset.py" --root "$DEMO_ROOT"
  python "$kit_dir/scripts/build_manifest.py" \
    --root "$DEMO_ROOT" \
    --output "$MANIFEST" \
    --check-decode 64
fi

if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]]; then
  echo "ERROR: smoke OUTPUT_DIR is not empty: $OUTPUT_DIR" >&2
  echo "Set OUTPUT_DIR to a new path." >&2
  exit 2
fi

REPO_DIR="$REPO_DIR" \
DATA_ROOT="$DEMO_ROOT" \
MANIFEST="$MANIFEST" \
OUTPUT_DIR="$OUTPUT_DIR" \
CONFIG="$kit_dir/configs/vits14_smoke.yaml" \
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
RESUME=0 \
exec bash "$kit_dir/launch/train_1gpu.sh"
