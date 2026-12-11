#!/usr/bin/env bash
# Purpose: encode a dataset into cached VAE latents with proxyposepro/preprocess_encode_multitetra_latents.py.
# Usage: scripts/encode_latents.sh DATA_DIR OUTPUT_DIR [RES=512] [FRAMES=49] [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: encode_latents.sh DATA_DIR OUTPUT_DIR [RES=512] [FRAMES=49] [extra flags]'; exit 0; fi
[ "$#" -ge 2 ] || fail 'Usage: encode_latents.sh DATA_DIR OUTPUT_DIR [RES=512] [FRAMES=49] [extra flags]'
DATA="$(absolute "$1")"; OUT="$(absolute "$2")"
need_dir "$DATA"
"$PYTHON" proxyposepro/preprocess_encode_multitetra_latents.py --data_dir "$DATA" --output_dir "$OUT" --res "${3:-512}" --num_frames "${4:-49}" "${@:5}"
