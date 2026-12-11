# Report-to-code reproducibility status

This page maps each report component to the code that implements it and lists what is still needed to
reproduce it. The synthetic CPU example makes the metric pipeline testable; full paper reproduction still
requires the assets and protocol work listed below. No paper numbers are hard-coded into the tests.

| Report component | Relevant code | Included / still required |
|---|---|---|
| Proxy generation and 6-DoF fitting | `infer_multitetra.py`, `fast_chunked.py`, `fit_tetra_poses.py`, `fit_fast.py` in `proxyposepro/` | Implementations included; three trained teacher/student checkpoints now supplied; base Wan weights and input clips required |
| Teacher training and student distillation | `train_partial_noise.py`, `distill_multitetra.py`, `distillation/`, `configs/teacher/`, `configs/student/` | Training code included; rendered data, latent caches and original training logs absent |
| Table 1, HO3D/YCBInEOAT | `scripts/eval_benchmark.sh`, `evaluation/evaluate_slam.py`, `evaluation/slam_metrics.py` | Window lists and four-query pipeline (placeholder points) included. Trained teacher/student weights are supplied. Converted benchmark data, the report's exact query points and raw results are missing |
| Table 1, other methods | Shared pose metric code | Third-party baseline runners, configurations, weights and prediction exports not included |
| Table 2, hand/face adaptation | `configs/posttrain/`, `train_partial_noise.py`, `teacher_infer_qfree.py`, `track_qfree.py` | Training/inference components included. Exact train/held-out manifests, task-specific metric aggregation, checkpoint selection and reference predictions still needed |
| Post-training scaling curves | Post-training configs and trainer | Exact data subsets, per-step checkpoints, evaluation exports and plotting script not included |
| Qualitative comparisons and automatic tracking figures | Inference, fitting and `render_axes_vis.py` | Can render new outputs with assets; original clips, queries, seeds and comparison outputs required to regenerate report figures |
| Report speed measurements | `fast_chunked.py` timing output | Must rerun with specified GPU, warm-up, query count, chunk overlap and timing boundaries; no timing logs included |

## Known differences from the report

- The benchmark runner now tracks four queries per sequence and the scorer averages over them (see README, "Four-query
  protocol"). **The query points are still placeholders** unless supplied with `--query_points` or present in `prompt_meta.json`;
  the report's exact points are not included, so do not compare these scores with the report until they are. Joint
  multi-query generation (all points in one video) is not used by the benchmark; each query is a separate run.
- The stage-1 configs (29 frames), the stage-2 learning rate (`5e-5`) and the DMD step count (10k) were set to the values the
  report describes. The supplied checkpoints may have been trained with earlier settings (25 frames, `1e-4`, 20k steps), so
  retraining from these configs is not guaranteed to reproduce them. Stage-1 latents must be encoded with 29 frames
  (`encode_latents.sh ... 256 29`).
- The teacher trainer is epoch-based (`num_epochs`), whereas the report describes fixed step budgets; the exact budgets are not
  recorded in the repo, so they were not changed.
- Post-training configs do not establish which clips produced each table/curve.
  A directory name or an epoch count is not an evaluation split or a step budget.

Use original run configs/logs to resolve these differences before claiming exact
reproduction. Changing config values alone would not verify the published numbers.

## Required external assets

| Asset | Expected location / interface | Status |
|---|---|---|
| Wan 1.3B / 14B base weights | `models/Wan-AI/`; `scripts/download_models.sh` | Download command provided; not bundled |
| Trained teacher adapter | `models/checkpoints/teacher_14b_lora.safetensors` | Supplied; header, model shapes and SHA-256 checked |
| Fine-tuned student adapter for DMD | `models/checkpoints/student_finetune_1.3b_lora.safetensors` | Supplied; header, model shapes and SHA-256 checked |
| Distilled student weights | `models/checkpoints/student_dmd_1.3b.safetensors` | Supplied; full DiT shapes and SHA-256 checked |
| Task-specific adapters | Explicit checkpoint argument to automatic/query inference | Not supplied |
| Training RGB/proxy pairs and latents | `data/`; config `latent_cache_dir` | Not supplied |
| Converted object benchmarks | Explicit `BENCHMARK_DIR`; see DATA_FORMAT.md | Not supplied |
| Hand/face training and held-out splits | Stable clip IDs, landmarks, ground truth and intrinsics | Not supplied |
| Original prediction/timing exports | JSONs plus run metadata | Not supplied |

The supplied checkpoint identities and hashes are in `configs/checkpoints.json`,
with installation instructions in `CHECKPOINTS.md`. For assets not bundled, add
accessible links and dataset access instructions. For each experiment,
retain config, checkpoint hash, seed, data split, dependency versions, hardware,
raw predictions and metrics. Keep datasets under their original access conditions.

## Suggested grading sequence

1. Run `python scripts/smoke_test.py` (CPU, optional) to check the metric pipeline on synthetic data.
2. Run the environment checker for a chosen GPU config and checkpoint.
3. With assets installed, run the documented tracking/evaluation command.
4. Compare only experiments with the same query, calibration and averaging protocol.

The existing code should not be described as reproducing **all** report results
until the missing assets and protocols above are supplied and exercised.
