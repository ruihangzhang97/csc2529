# ProxyPosePro

Multi-point 6-DoF tracking with video diffusion models.

Given a video and a set of points in the first frame, ProxyPosePro returns a rotation and translation for every
point in every frame. It works in two steps:

1. **Proxy generation.** A fine-tuned Wan2.1 video model generates a *proxy video* in which each point is drawn as
   a small coloured tetrahedron that moves rigidly with the surface around it.
2. **Pose fitting.** A tracker detects the four markers of each tetrahedron in every frame and solves for its pose
   with Hungarian matching and robust PnP.

We train a 14B teacher, then distill it into a 1.3B student with a 4-step sampler.

## Installation

```bash
bash env/setup_env.sh
conda activate proxyposepro
bash scripts/download_models.sh              # Wan2.1-T2V-1.3B  (~17 GB)
bash scripts/download_models.sh --with-14b   # also Wan2.1-T2V-14B (~70 GB, teacher only)
```

Pinned packages are in `env/requirements.txt`; the full environment we used (Python 3.10, PyTorch 2.11, CUDA 13)
is in `env/requirements_full_freeze.txt`. Other CUDA/PyTorch combinations may not work.

Run examples from the repository root. Set `PYTHON=/path/to/python` to choose the interpreter for shell
launchers; every launcher accepts `--help`. To check a configuration before launching:

```bash
python scripts/check_environment.py --gpu \
  --config configs/student_1.3b_512_49f_eval.yaml \
  --checkpoint models/checkpoints/student_dmd_1.3b.safetensors --checkpoint-kind full
```

Estimated GPU memory: student inference ~40 GB, teacher inference 80 GB, training 8 × 80 GB.

## Checkpoints

Three trained checkpoints (~3.63 GB total) are supplied separately. Keep the filenames unchanged:

| File | Purpose |
|---|---|
| `teacher_14b_lora.safetensors` | 14B teacher LoRA (teacher inference, DMD supervision) |
| `student_finetune_1.3b_lora.safetensors` | 1.3B fine-tuning LoRA (initializes DMD training) |
| `student_dmd_1.3b.safetensors` | Distilled 1.3B DiT (four-step student inference) |

```bash
python scripts/install_checkpoints.py /path/to/checkpoints   # add --link to avoid copying
python scripts/verify_checkpoints.py
```

This copies the files into `models/checkpoints/` and checks their SHA-256 hashes (see
[CHECKPOINTS.md](CHECKPOINTS.md)). Base Wan weights still come from `download_models.sh`.

DMD training starts fresh by default (`student_init: null`). To start from the distilled student, pass
`--student_init models/checkpoints/student_dmd_1.3b.safetensors` (weights only, no optimizer state).
These are the general teacher/student models, not task-specific adapters.

## Quick start: track points in a video

```bash
bash scripts/track_video.sh models/checkpoints/student_dmd_1.3b.safetensors video.mp4 "220,300;260,310" outputs/my_video
```

The points are pixel coordinates `x,y` separated by `;`, given in the 512×512 square centre crop of the first frame.
Extra flags are passed to `proxyposepro/fast_chunked.py`:

| Flag | Meaning |
|---|---|
| `--start_frame`, `--end_frame` | frame range to track |
| `--crop_x0`, `--crop_w` | use a different square crop |

The output folder contains:

| File | Contents |
|---|---|
| `tracks.json` | per point and frame: rotation `R`, translation `t`, and a validity flag `ok` |
| `visualization_axes.mp4` | input, proxy and 6-DoF axes side by side |
| `result.json` | timing |

Translations are relative, in units of each point's first-frame depth. To get metric units, multiply by a known
depth from a depth sensor or a monocular estimate. Unless intrinsics are given, the camera is assumed to have a
45° field of view.

To run the 14B teacher on a clip instead:

```bash
python proxyposepro/infer_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml \
    --lora models/checkpoints/teacher_14b_lora.safetensors --video video.mp4 --queries "220,300;260,310" --res 512 --out_dir outputs/teacher
```

## Training

### 1. Data

Training pairs are rendered in Blender from Objaverse assets. Each pair is an RGB video (`rgb.mp4`) and a proxy
video (`proxy.mp4`) that shows one tetrahedron per point following its ground-truth trajectory.

- `data_generation/blender_generation/blender_datagen_compose.py` composes and simulates the scenes. It needs `bpy`.
- `data_generation/proxy_generation/build_multi_tetra_dataset.py` renders the proxy videos and writes the manifest.

Then encode the pairs into VAE latents:

```bash
bash scripts/encode_latents.sh data/generated data/latents/pp2_latents       256 29   # stage 1
bash scripts/encode_latents.sh data/generated data/latents/512.latents.49f   512 49   # stages 2-3, student
```

Add `--task_id i --num_tasks N` to split the encoding across GPUs.

### 2. Teacher (Wan2.1-T2V-14B, LoRA rank 64)

Train in three stages. Each stage starts from the previous stage's checkpoint.

```bash
NGPU=8 bash scripts/train_teacher.sh 1                                   # 256 px, 29 frames
NGPU=8 bash scripts/train_teacher.sh 2 <stage-1 step_N.safetensors>      # 512 px, 29 frames
NGPU=8 bash scripts/train_teacher.sh 3 <stage-2 step_N.safetensors>      # 512 px, 49 frames
```

The later-stage configs choose either the first proxy frame or the first 13 frames;
stage 1 conditions on one frame. The
13-frame case matches how later chunks of a long video are generated. Checkpoints are written to
`outputs/checkpoints/<run>/checkpoints/`. To resume a run, pass `--resume_from <checkpoint>`.

### 3. Student (Wan2.1-T2V-1.3B)

```bash
NGPU=8 bash scripts/train_student.sh finetune   # LoRA fine-tuning, 256 px, 29 frames
NGPU=8 bash scripts/train_student.sh dmd        # DMD distillation from the teacher, 512 px, 49 frames
```

Before running `dmd`, set these in `configs/student/dmd_1.3b_512_49f.yaml`:

| Key | Value |
|---|---|
| `teacher_lora` | `models/checkpoints/teacher_14b_lora.safetensors` |
| `student_lora` | `models/checkpoints/student_finetune_1.3b_lora.safetensors` |
| `student_init` | a full-DiT DMD checkpoint to continue from; leave `null` to start fresh |

The result is a full DiT checkpoint such as `student_step_N.safetensors`, used by
`track_video.sh`. The supplied distilled result is `student_dmd_1.3b.safetensors`.
Do not pass the fine-tuning LoRA to the student inference command.

### 4. Post-training for hands and faces (optional)

These runs start from the stage-3 teacher:

```bash
NGPU=1 bash scripts/posttrain.sh hands_query     <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh hands_automatic <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh faces_query     <stage-3 checkpoint>
NGPU=1 bash scripts/posttrain.sh faces_automatic <stage-3 checkpoint>
```

- **Query models.** Every landmark (fingertips and wrist, or face regions) has a fixed colour.
- **Automatic models.** These are trained with the first proxy frame fully noised, so they need no input points.
  Run them with `teacher_infer_qfree.py`, which generates the proxy video, followed by `track_qfree.py`, which
  finds and tracks each landmark.

## Evaluation (HO3D, YCBInEOAT)

```bash
bash scripts/eval_benchmark.sh student models/checkpoints/student_dmd_1.3b.safetensors ho3d      <benchmark_dir> outputs/eval/ho3d_student
bash scripts/eval_benchmark.sh teacher models/checkpoints/teacher_14b_lora.safetensors ycbineoat <benchmark_dir> outputs/eval/ycb_teacher
```

**Benchmark format.** See [the data contract](docs/DATA_FORMAT.md). `evaluation/dataset.py` reads one folder per sequence, containing colour frames, per-frame
object poses in `meta/`, `prompt_meta.json` and `frame_meta.json`. The evaluated 49-frame windows are listed in
`evaluation/benchmarks/<benchmark>/w1_f49.json`.

**Four-query protocol.** Each sequence is tracked from `--num_queries` independent query pixels (default 4). Points come from
`--query_points "u,v;u,v;u,v;u,v"` (alias `--input`, full-image pixel coordinates, used for every scene) or, if omitted, from the
first entries of `pixel_coordinates` in `prompt_meta.json`. **Any shortfall is filled with placeholder points** (a 2x2 grid around the
image centre, `PLACEHOLDER_QUERY_FRACTIONS` in `eval_benchmark_multitetra.py`); these are stand-ins, not the report's query points,
and the runner prints a warning when it uses them. Pass the real points before quoting numbers:

```bash
bash scripts/eval_benchmark.sh student models/checkpoints/student_dmd_1.3b.safetensors ho3d <benchmark_dir> outputs/eval/ho3d_q4 \
  --query_points "320,240;300,260;340,220;310,250"
```

Predictions are anchored to the first-frame ground-truth object pose and translations are scaled with first-frame ground-truth depth. The
scorer evaluates every (video, query) track separately and averages all of them equally (the mean over the queries of a video, then
over videos). ATE/RPE-t are millimetres, ARE/RPE-r are degrees, and 2D error is pixels. Use stride 1 with the packaged 49-frame
windows. Inference costs scale with the number of queries.

Use a fresh output directory for each run. Predictions and scores are written to
`results.json` and `metrics.json`; the table printer safely ignores predictions.
To rescore existing predictions without GPU inference:

```bash
python -m evaluation.evaluate_slam --uniform_root data/benchmark \
  --filter_json evaluation/benchmarks/ho3d/w1_f49.json \
  --results_json outputs/eval/ho3d_student/results.json \
  --output outputs/eval/ho3d_student/metrics.json --label student
```

## Repository layout

| Path | Contents |
|---|---|
| `proxyposepro/` | training, inference, tracking and evaluation scripts |
| `diffsynth/` | Vendored and modified [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio); only the Wan2.1 video code is used by ProxyPosePro, the Flux/Qwen/Z-Image modules are unused upstream code |
| `distillation/` | DMD and consistency distillation |
| `evaluation/` | benchmark loaders, metrics and window lists |
| `data_generation/` | Blender scene rendering and proxy video rendering |
| `configs/` | teacher stages, student, evaluation, post-training |
| `scripts/` | shell entry points for each stage |
| `env/` | conda environment and requirements |
| `models/`, `data/`, `outputs/` | default locations for weights, data and results |

Main scripts in `proxyposepro/`:

| Script | Purpose |
|---|---|
| `train_partial_noise.py` | LoRA training of the teacher and student |
| `distill_multitetra.py` | DMD distillation |
| `preprocess_encode_multitetra_latents.py` | video pairs to latents |
| `fast_chunked.py` | student inference on long videos |
| `infer_multitetra.py` | teacher inference |
| `fit_tetra_poses.py`, `fit_fast.py` | marker detection and pose fitting |
| `eval_student.py`, `eval_benchmark_multitetra.py` | benchmark inference |
| `train_gt.py` | post-training on ground-truth proxies |
| `teacher_infer_qfree.py`, `track_qfree.py` | automatic tracking |
| `render_axes_vis.py` | visualisation |

To keep weights, data or results elsewhere, set `PP_MODELS`, `PP_TRAIN_DATA`, `PP_OUT` and `PP_BENCH`.
`env/paths.env.example` shows an example. Known `models/`, `data/` and `outputs/` prefixes in training/inference configs are
resolved through these overrides. Absolute paths are kept as supplied. `PP_BENCH`
is a separate override; evaluation shell commands take their benchmark directory
explicitly. No paths are changed inside text prompts.

## Validation and reproducibility

See [validation notes](docs/VALIDATION.md) for what was tested and
[reproducibility status](docs/REPRODUCIBILITY.md) for which report results the code covers and which assets
(datasets, baselines, the report's exact query points) are not included. `diffsynth/LICENSE` applies to the vendored code.
