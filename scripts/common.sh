#!/usr/bin/env bash
# Usage: source "$(dirname "$0")/common.sh"   (not run directly)
# Shared launcher utilities. Explicit paths are relative to the caller's directory.
set -euo pipefail
CALLER_DIR="$PWD"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fail() { echo "Error: $*" >&2; exit 2; }
absolute() { case "$1" in /*) printf '%s\n' "$1";; *) printf '%s/%s\n' "$CALLER_DIR" "$1";; esac; }
need_file() { [ -f "$1" ] || fail "Missing file: $1. See README.md and docs/REPRODUCIBILITY.md for required assets."; }
need_dir() { [ -d "$1" ] || fail "Missing directory: $1"; }
cd "$REPO_ROOT"
