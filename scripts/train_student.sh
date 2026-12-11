#!/usr/bin/env bash
# Purpose: train the 1.3B student, either supervised finetuning or DMD distillation. NGPU sets the process count.
# Usage: scripts/train_student.sh finetune|dmd [extra flags]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: train_student.sh finetune|dmd [extra flags]'; exit 0; fi
[ "$#" -ge 1 ] || fail 'Usage: train_student.sh finetune|dmd [extra flags]'
case $1 in
  finetune) "$PYTHON" -m accelerate.commands.launch --num_processes "${NGPU:-1}" --mixed_precision no \
                proxyposepro/train_partial_noise.py --config configs/student/finetune_1.3b_256_29f.yaml "${@:2}" ;;
  dmd)      "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "${NGPU:-1}" proxyposepro/distill_multitetra.py dmd \
                --config configs/student/dmd_1.3b_512_49f.yaml "${@:2}" ;;
  *) echo "usage: train_student.sh finetune|dmd [extra args]"; exit 1 ;;
esac
