#!/usr/bin/env bash
# Purpose: track query points through a video with a checkpoint, then render axis visualisations.
# Usage: scripts/track_video.sh CHECKPOINT VIDEO "x,y;x,y" OUTPUT_DIR [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: track_video.sh CHECKPOINT VIDEO "x,y;x,y" OUTPUT_DIR [extra flags]'; exit 0; fi
[ "$#" -ge 4 ] || fail 'Usage: track_video.sh CHECKPOINT VIDEO "x,y;x,y" OUTPUT_DIR [extra flags]'
CKPT="$(absolute "$1")"; VIDEO="$(absolute "$2")"; OUT="$(absolute "$4")"
need_file "$CKPT"; need_file "$VIDEO"
"$PYTHON" proxyposepro/fast_chunked.py --checkpoint "$CKPT" --video "$VIDEO" --queries "$3" --out_dir "$OUT" --distinct_hues --vis "${@:5}"
"$PYTHON" proxyposepro/render_axes_vis.py "$OUT"
