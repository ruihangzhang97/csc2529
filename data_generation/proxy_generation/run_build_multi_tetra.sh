#!/usr/bin/env bash
# Purpose: build the multi-tetra proxy dataset (build_multi_tetra_dataset.py): 600 clips, 2 sets per clip, latent-res 256.
# Usage: [PP_TRAIN_DATA=<data root>] [SLURM_ARRAY_TASK_ID=i SLURM_ARRAY_TASK_COUNT=n] bash run_build_multi_tetra.sh
# Output goes to ${PP_TRAIN_DATA:-../../data}/generated.multi_tetra.v1; work is split across Slurm array tasks.
set -euo pipefail
cd "$(dirname "$0")"
python build_multi_tetra_dataset.py \
  --out "${PP_TRAIN_DATA:-../../data}/generated.multi_tetra.v1" \
  --num-clips 600 --sets-per-clip 2 --latent-res 256 \
  --task-id "${SLURM_ARRAY_TASK_ID:-0}" --num-tasks "${SLURM_ARRAY_TASK_COUNT:-1}"
