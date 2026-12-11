#!/usr/bin/env python
"""Evaluation entry point for the distilled few-step student.

Re-uses the benchmark evaluation (eval_benchmark_multitetra) but swaps in (a) a pipeline builder that loads the full distilled DiT weights
(instead of base weights + LoRA) and (b) a sampler that runs the N-step student (default 4) instead of the 50-step teacher schedule.
Extra option: --student_steps N.
"""
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

import _setup_path
from checkpoint_utils import inspect_checkpoint
import eval_benchmark_multitetra as ev

from distillation.common import Cond, make_grid, student_sample, student_sigmas

im = ev.im


def build_student_pipeline(cfg, student_path, device="cuda"):
    """Build the Wan pipeline with the full distilled student DiT loaded strictly from `student_path`; the text encoder is dropped after encoding the fixed prompt.
    Returns (pipe, prompt context), mirroring infer_multitetra.build_pipeline."""
    import json
    inspect_checkpoint(student_path, expected_kind="full")
    paths = json.loads(cfg.model_paths)
    pipe = im.WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device, model_configs=[im.ModelConfig(path=p) for p in paths],
        tokenizer_config=im.ModelConfig(cfg.tokenizer_path), redirect_common_files=False)
    pipe.dit.has_image_input = True
    pipe.dit.use_token_concat = True
    pipe.dit.require_vae_embedding = False
    context = im.encode_prompt(pipe, cfg.prompt).to(device=device, dtype=torch.bfloat16)
    if context.dim() == 2:
        context = context.unsqueeze(0)
    # The prompt embedding is fixed, so free the text encoder and tokenizer.
    pipe.text_encoder = None
    pipe.tokenizer = None
    pipe.dit.load_state_dict(load_file(student_path, device=str(device)), strict=True)
    print(f"Loaded student DiT {student_path}", flush=True)
    pipe.dit.eval()
    return pipe, context


def make_student_sampler(num_steps, grid_steps=50, shift=5.0):
    """Return a drop-in replacement for infer_multitetra.sample that runs the few-step student (sigmas picked from a shifted 50-step grid) and prints timing.
    Only frame-1 conditioning (npf == 1) is supported; the first latent frame is returned unchanged and concatenated with the sampled remainder."""
    # Pick `num_steps` noise levels from the (shifted) 50-step grid; these are the student's sampling schedule.
    sigmas = student_sigmas(make_grid(grid_steps, shift), num_steps)
    times = []

    def sample(pipe, context, zs, z_f1, num_frames_lat, npf, noise_offset, steps=50, seed=0):
        """Student sampling: condition on the clean first proxy latent z_f1 (plus the source latents zs) and denoise the remaining latent frames in a few steps."""
        assert npf == 1, "the student was distilled with frame-1 conditioning only"
        torch.manual_seed(seed)
        zs = zs.to(pipe.device, torch.bfloat16)
        z_f1 = z_f1.to(pipe.device, torch.bfloat16)
        cond = Cond(y=zs, z_f1=z_f1, noise_f1=torch.randn_like(z_f1), context=context)
        torch.cuda.synchronize()
        t0 = time.time()
        x0 = student_sample(pipe.dit, cond, sigmas, zs[:, :, 1:].shape, noise_offset)
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        print(f"student sampling: {len(sigmas)} steps in {times[-1]:.2f} s (mean {sum(times) / len(times):.2f} s "
              f"over {len(times)} clips)", flush=True)
        return torch.cat([z_f1, x0.to(z_f1.dtype)], dim=2)

    print(f"student sampler: {len(sigmas)} steps, sigmas {[round(float(s), 4) for s in sigmas]}", flush=True)
    return sample


if __name__ == "__main__":
    n = 4
    if "--student_steps" in sys.argv:
        i = sys.argv.index("--student_steps")
        n = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    # Monkey-patch the evaluation module so it builds the student pipeline and samples with the student, then run its normal main().
    im.build_pipeline = build_student_pipeline
    im.sample = make_student_sampler(n)
    ev.main()
