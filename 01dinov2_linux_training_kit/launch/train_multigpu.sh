#!/usr/bin/env bash
set -euo pipefail

kit_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${REPO_DIR:?Set REPO_DIR to the official DINOv2 checkout}"
: "${DATA_ROOT:?Set DATA_ROOT to the image-tree root}"
: "${MANIFEST:?Set MANIFEST to the .npy manifest}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the training output directory}"

CONFIG="${CONFIG:-${kit_dir}/configs/vitb14_scratch.yaml}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
RESUME="${RESUME:-0}"
PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS:-}"

[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
  echo "ERROR: NPROC_PER_NODE must be a positive integer." >&2
  exit 2
}

for path_value in "$REPO_DIR" "$DATA_ROOT" "$MANIFEST" "$OUTPUT_DIR" "$CONFIG"; do
  if [[ "$path_value" == *:* ]]; then
    echo "ERROR: paths containing ':' are unsupported by DINOv2 dataset strings: $path_value" >&2
    exit 2
  fi
done

[[ -f "$REPO_DIR/dinov2/train/train.py" ]] || {
  echo "ERROR: invalid REPO_DIR: $REPO_DIR" >&2
  exit 2
}
[[ -d "$DATA_ROOT" ]] || {
  echo "ERROR: DATA_ROOT does not exist: $DATA_ROOT" >&2
  exit 2
}
[[ -f "$MANIFEST" ]] || {
  echo "ERROR: MANIFEST does not exist: $MANIFEST" >&2
  exit 2
}
[[ -f "$CONFIG" ]] || {
  echo "ERROR: CONFIG does not exist: $CONFIG" >&2
  exit 2
}

if [[ "$RESUME" != "1" && -d "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]]; then
  echo "ERROR: OUTPUT_DIR is not empty. Set RESUME=1 to resume, or use a new directory." >&2
  exit 2
fi

resume_args=()
if [[ "$RESUME" != "1" ]]; then
  resume_args+=(--no-resume)
fi

config_overrides=(
  "train.dataset_path=ImageList:root=${DATA_ROOT}:extra=${MANIFEST}"
)
if [[ -n "$PRETRAINED_WEIGHTS" ]]; then
  [[ -f "$PRETRAINED_WEIGHTS" ]] || {
    echo "ERROR: PRETRAINED_WEIGHTS does not exist: $PRETRAINED_WEIGHTS" >&2
    exit 2
  }
  config_overrides+=("student.pretrained_weights=${PRETRAINED_WEIGHTS}")
fi

cd "$REPO_DIR"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "repo: $REPO_DIR"
echo "config: $CONFIG"
echo "data root: $DATA_ROOT"
echo "manifest: $MANIFEST"
echo "output: $OUTPUT_DIR"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "processes per node: $NPROC_PER_NODE"
echo "resume: $RESUME"

exec torchrun \
  --standalone \
  --nproc-per-node="$NPROC_PER_NODE" \
  dinov2/train/train.py \
  --config-file "$CONFIG" \
  --output-dir "$OUTPUT_DIR" \
  "${resume_args[@]}" \
  "${config_overrides[@]}" \
  "$@"
