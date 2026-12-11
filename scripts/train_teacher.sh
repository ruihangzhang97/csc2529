#!/usr/bin/env bash
# Purpose: train the 14B teacher in curriculum stage 1, 2 or 3 (stages 2 and 3 resume from the previous stage checkpoint). NGPU sets the process count.
# Usage: scripts/train_teacher.sh 1|2|3 [PREVIOUS_CHECKPOINT] [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: train_teacher.sh 1|2|3 [PREVIOUS_CHECKPOINT] [extra flags]'; exit 0; fi
[ "$#" -ge 1 ] || fail 'Usage: train_teacher.sh 1|2|3 [PREVIOUS_CHECKPOINT] [extra flags]'
STAGE=$1; shift
INIT=""
if [[ "${1:-}" != --* && -n "${1:-}" ]]; then INIT="$(absolute "$1")"; need_file "$INIT"; shift; fi
if [[ "$STAGE" != 1 && -z "$INIT" ]]; then fail "Stages 2 and 3 require the previous stage checkpoint"; fi
case $STAGE in
  1) CFG=configs/teacher/stage1_14b_256_29f.yaml ;;
  2) CFG=configs/teacher/stage2_14b_512_29f.yaml ;;
  3) CFG=configs/teacher/stage3_14b_512_49f.yaml ;;
  *) echo "stage must be 1, 2 or 3"; exit 1 ;;
esac
if [ -n "$INIT" ]; then set -- --resume_from "$INIT" "$@"; fi
"$PYTHON" -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
    proxyposepro/train_partial_noise.py --config "$CFG" "$@"
