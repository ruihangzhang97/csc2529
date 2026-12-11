# Trained checkpoints

The author supplied these three checkpoints. Their headers and file integrity have
been checked; no GPU accuracy or speed result is inferred from these checks.

| Filename | Type | Size (decimal GB) | Tensors |
|---|---|---:|---:|
| `teacher_14b_lora.safetensors` | lora | 0.614 | 800 |
| `student_finetune_1.3b_lora.safetensors` | lora | 0.175 | 600 |
| `student_dmd_1.3b.safetensors` | full | 2.838 | 825 |

## Install and verify

In the full submission ZIP these are already under `models/checkpoints/`. In the
small website code download, copy the separately supplied checkpoint folder:

```bash
python scripts/install_checkpoints.py /path/to/checkpoints
python scripts/verify_checkpoints.py
```

Use `--link` only for a local installation where the original folder will remain
available. The packaging script dereferences those links and puts real checkpoint
bytes in the full archive:

```bash
python scripts/package_submission.py --with-checkpoints --output ../proxyposepro-submission.zip
```

The full archive contains code plus these project weights, approximately 3.63 GB.
The base Wan models and evaluation data remain separate. The small code ZIP and
web explorer exclude binary model weights.

## Which checkpoint to run

**Student video tracking (4 denoising steps):**

```bash
bash scripts/track_video.sh models/checkpoints/student_dmd_1.3b.safetensors \
  video.mp4 "220,300;260,310" outputs/my_video
```

**Teacher inference (14B):**

```bash
python proxyposepro/infer_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml \
  --lora models/checkpoints/teacher_14b_lora.safetensors \
  --video video.mp4 --queries "220,300;260,310" --res 512 --out_dir outputs/teacher
```

**DMD training initialization:** the config now names the teacher adapter and
`student_finetune_1.3b_lora.safetensors`. The fine-tuning adapter is not the distilled
student and must not be passed to `track_video.sh`. The `--checkpoint` option in
`fast_chunked.py` accepts the full student; the old `--lora` spelling remains an alias.

The safetensors files contain no run metadata. Their names and structures identify
the intended model roles, but do not prove the training step, data split or reported
benchmark score. Keep the original experiment logs if those details are needed.
These are general teacher/student weights, not specialized hand/face checkpoints.

## SHA-256 checksums

`teacher_14b_lora.safetensors`

```text
10c35ca9e7b066c072cab97f25499989f882bb436aa116115624e4741831b051
```

`student_finetune_1.3b_lora.safetensors`

```text
a9f518812253f6bba6e20aca6b76060eb6895c59a76113b117974c187e9d0a89
```

`student_dmd_1.3b.safetensors`

```text
229f59d2d54ac95bed706b1b3dbcb9366c1aaf0a5b88a10c8b2d35467ec8759d
```

## Architecture checks

The teacher adapter has 400 rank-64 A/B pairs, all matching the 14B model's target
matrices. The fine-tuned student adapter has 300 matching rank-64 pairs. The full
student's 825 tensor names and shapes exactly match the supplied 1.3B Wan DiT model
class. These checks use tensor metadata and meta-device model allocation; they
confirm structural compatibility, not a successful GPU forward pass.
