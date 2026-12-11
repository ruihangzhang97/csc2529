#!/usr/bin/env bash
# Purpose: create the conda environment from environment.yml (requires conda).
# Usage: bash env/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"
command -v conda >/dev/null 2>&1 || { echo "Install Miniconda or Anaconda first, then rerun this script." >&2; exit 1; }
conda env create -f environment.yml
echo "Done. Run: conda activate proxyposepro"
