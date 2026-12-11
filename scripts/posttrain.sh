#!/usr/bin/env bash
# Purpose: post-train from a checkpoint on hands or faces data (query or automatic mode) via train_partial_noise.py. NGPU sets the process count.
# Usage: scripts/posttrain.sh hands_query|hands_automatic|faces_query|faces_automatic CHECKPOINT [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: posttrain.sh hands_query|hands_automatic|faces_query|faces_automatic CHECKPOINT [extra flags]'; exit 0; fi
[ "$#" -ge 2 ] || fail 'Usage: posttrain.sh hands_query|hands_automatic|faces_query|faces_automatic CHECKPOINT [extra flags]'
CKPT="$(absolute "$2")"
need_file "$CKPT"
case $1 in
  hands_query) CFG=configs/posttrain/hands_query_ego100.yaml ;;
  hands_automatic) CFG=configs/posttrain/hands_automatic_ego100.yaml ;;
  faces_query) CFG=configs/posttrain/faces_query_5pt.yaml ;;
  faces_automatic) CFG=configs/posttrain/faces_automatic_5pt.yaml ;;
  *) echo "task: hands_query | hands_automatic | faces_query | faces_automatic"; exit 1 ;;
esac
"$PYTHON" -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
    proxyposepro/train_partial_noise.py --config "$CFG" --resume_from "$CKPT" "${@:3}"
