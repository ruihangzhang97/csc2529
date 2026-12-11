# Validation of submission cleanup

Checked on 2026-12-11 using the locally available Python 3.9 environment with NumPy.
The documented full research environment uses Python 3.10; it was not installed or
validated during this cleanup. No model training or GPU inference was performed.

## Passed

- `python -m unittest discover -s tests -v`: 10 tests.
- End-to-end synthetic evaluation through the actual dataset loader and scorer:
  perfect poses give zero error; a constant 10 mm shift gives 10 mm ATE and 1 px
  reprojection error, with zero relative-pose error.
- A 90-degree rotation gives the expected absolute rotation error.
- Nonzero window anchor and object ID zero are exercised by the fixtures.
- Missing scenes, duplicate predictions, and empty evaluations are rejected.
- The metrics table tolerates prediction and configuration JSONs in its directory.
- Environment path overrides work for model lists, output paths and regular prompts.
- Launcher help works from outside the repository without GPU imports.
- Invalid model selections fail early; teacher stage 1 allows no initial checkpoint.
- All 161 Python files parse; all shell scripts pass `bash -n`; all YAML configs parse.
- CPU prerequisite check passes. Checking the teacher config correctly reports
  missing model shards, tokenizer and latent cache with a nonzero exit status.

## Not verified

Clean installation of the full pinned GPU environment; pretrained weight downloads;
CUDA inference or training; claimed memory/FPS; accuracy on real benchmarks;
reproduction of report tables/figures. See REPRODUCIBILITY.md for required assets
and protocol differences. The synthetic fixture only validates the scoring code.

## Changes made

Added CPU smoke/regression tests, prerequisite checking, data-format and
reproducibility documentation. Fixed mixed-JSON table output, path expansion,
zero-valued object IDs, and silent evaluator skips. Added explicit launcher usage,
argument checks, caller-relative file handling, interpreter selection and protection
against reusing benchmark prediction outputs. Deferred image/mesh dependencies so
pose scoring can run with NumPy alone. Replaced private checkpoint defaults in the
DMD config with documented asset locations; left the supplied training schedules
unchanged because original run records are needed to reconcile them with the report.

## Naming and Conda update

The project directory and launcher paths are now `proxyposepro/`. Both setup
paths use Conda: `proxyposepro-cpu` for the CPU checks and `proxyposepro` for
the full GPU environment. The environment definitions were parsed and the CPU
regression suite was rerun in the existing local interpreter; a fresh Conda
environment and the full GPU dependencies were not installed during this edit.

## Supplied checkpoint integration

Three author-supplied BF16 checkpoints were inspected without loading their full
weights into RAM. File lengths, tensor offsets, shapes and SHA-256 hashes pass.
Both rank-64 adapters match the target matrices in the supplied Wan model classes:
400 pairs for the 14B teacher and 300 pairs for the 1.3B fine-tuned student. The full
student's 825 tensor names and shapes exactly match the 1.3B DiT state dictionary.
Model-shape checks used meta-device allocations; no forward pass was run.

The CPU suite now passes 16 tests, including adapter/full-model confusion, truncated
files, payload corruption, non-overwriting installation and repeatable local links.
The new student `--checkpoint` spelling retains `--lora` as a compatibility alias.
Installed weights are available under `models/checkpoints/`; the portable full ZIP
stores the actual bytes, while the website's small code ZIP excludes model binaries.
CUDA execution and real-benchmark reproduction remain unverified.
