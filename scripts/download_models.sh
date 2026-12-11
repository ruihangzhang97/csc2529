#!/usr/bin/env bash
# Purpose: download the base Wan2.1-T2V-1.3B (and optionally 14B) weights from Hugging Face into the models directory.
# Usage: scripts/download_models.sh [--with-14b]
source "$(dirname "$0")/common.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'Usage: download_models.sh [--with-14b] (base Wan weights only; needs network and disk space)'; exit 0; fi
[[ "$#" == 0 || ( "$#" == 1 && "$1" == --with-14b ) ]] || fail "Expected only --with-14b or no arguments"
"$PYTHON" - "$@" <<'PYTHON'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from pp_paths import MODELS
repos = ["Wan-AI/Wan2.1-T2V-1.3B"] + (["Wan-AI/Wan2.1-T2V-14B"] if "--with-14b" in sys.argv else [])
for repo in repos:
    snapshot_download(repo, local_dir=str(Path(MODELS) / repo))
    print("Downloaded base model:", repo)
print("Trained project checkpoints must be supplied separately; see docs/REPRODUCIBILITY.md")
PYTHON
