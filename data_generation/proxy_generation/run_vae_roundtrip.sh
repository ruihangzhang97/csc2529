#!/usr/bin/env bash
# Purpose: run the VAE round-trip proxy-fidelity sweep (vae_roundtrip_test.py) on a GPU node, printing GPU info first.
# Usage: [PP_OUT=<outputs root>] [SLURM_ARRAY_TASK_ID=i SLURM_ARRAY_TASK_COUNT=n] bash run_vae_roundtrip.sh
# Results go to ${PP_OUT:-../../outputs}/vae_roundtrip; configs are split across Slurm array tasks.
set -euo pipefail
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total --format=csv
python vae_roundtrip_test.py \
  --out-dir "${PP_OUT:-../../outputs}/vae_roundtrip" \
  --task-id "${SLURM_ARRAY_TASK_ID:-0}" --num-tasks "${SLURM_ARRAY_TASK_COUNT:-1}"
