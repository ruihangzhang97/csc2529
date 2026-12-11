#!/usr/bin/env python3
"""Post-training of the 4-step student with a plain regression loss against ground-truth proxy latents.

Starts from a distilled student checkpoint (--init) and fine-tunes all DiT weights on (source latents, GT proxy latents) pairs: at each step a random
student sampling stage j is chosen, the student is rolled out without gradient from noise to the noise level of stage j, and then one gradient step
trains the student's x0 prediction at that stage to match the GT proxy latent (MSE). The number of clean conditioning latent frames is randomly 1 or 4
(--npf_choices). Periodically evaluates 4-step samples against GT latents, writes comparison videos and saves checkpoints.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

import _setup_path
import distill_multitetra as dm
import distillation.common as common

PROMPT = ("Many small soft glowing colored blobs moving against a pure black background. The blobs come in groups "
          "of four; each group has its own saturated color and marks the four corners of a small rigid tetrahedron "
          "attached to the surface it is tracking. Every group keeps its color for the entire video. Round "
          "soft-edged blobs, no lines, no texture, no extra objects, static camera, high contrast.")
import os
# Base model directory (override with the PP_MODELS environment variable).
WAN = Path(os.environ.get("PP_MODELS", "models")) / "Wan-AI"


def main():
    """Parse options, set up distributed training, then run the train loop with periodic evaluation (see module docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", nargs="+", required=True)
    ap.add_argument("--init", required=True, help="full student checkpoint (student_step_N.safetensors)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--save_at", default="0,50,100,200,300,500,750,1000")
    ap.add_argument("--npf_choices", default="1,4")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_npf", type=int, default=1, help="condition frames (latent) for the save-time eval samples; 0 = query-free")
    ap.add_argument("--prompt", default=PROMPT, help="text prompt (default: the DMD / teacher training prompt)")
    ap.add_argument("--n_vis", type=int, default=12, help="save comparison videos for the first n pairs only")
    a = ap.parse_args()

    rank, world, device = common.setup_distributed()
    out = Path(a.out)
    if rank == 0:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a) | {"world_size": world}, indent=1))
    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)
    # Route the generic distillation code through this project's DiT loader and multi-frame conditioning.
    common.load_dit = dm.load_dit
    common.make_cond, common.predict_v = dm.multiframe_cond([int(c) for c in a.npf_choices.split(",")])
    eval_make_cond, _ = dm.multiframe_cond([a.eval_npf])

    data = common.LatentPairDataset(a.latents, max_latent_frames=13)
    names = [Path(p).stem for p in a.latents]
    loader = common.infinite_loader(data, seed=a.seed, num_workers=0)
    # Student initialised from a full distilled checkpoint; all parameters are trained.
    student = dm.load_dit(WAN / "Wan2.1-T2V-1.3B", device, full_state_path=a.init)
    student.requires_grad_(True).train()
    vae, context = common.load_vae_and_context(WAN / "Wan2.1-T2V-1.3B", a.prompt, device)
    # AdamW with fp32 master weights for the bf16 model.
    opt = common.MasterAdamW(student.parameters(), lr=a.lr)
    # The student's 4 noise levels, taken from a shifted 50-step grid.
    sigmas = common.student_sigmas(common.make_grid(50, 5.0), 4)
    common.log(f"{len(data)} pairs, {world} GPUs (global batch {world}), lr {a.lr}, {a.steps} steps, "
               f"student sigmas {sigmas.tolist()}")

    save_at = {int(s) for s in a.save_at.split(",")}
    metrics = []

    def evaluate(step):
        """Sample the 4-step student on the data (sharded across ranks), record latent MSE to GT, save comparison videos for the first n_vis pairs,
        and on rank 0 write metrics.json and (for step > 0) a checkpoint."""
        # Evaluation uses a fixed seed per pair so results are comparable across checkpoints.
        student.eval()
        vis = out / "vis" / f"step_{step}"
        vis.mkdir(parents=True, exist_ok=True)
        mine = {}
        for i in range(rank, len(names), world):
            batch = {k: v.unsqueeze(0) for k, v in data[i].items()}
            torch.manual_seed(1234 + i)
            cond, x0 = eval_make_cond(batch, context, device)
            gen = common.student_sample(student, cond, sigmas, x0.shape)
            mine[names[i]] = F.mse_loss(gen.float(), x0.float()).item()
            if i < a.n_vis:
                common.save_comparison(vae, cond, [gen, x0], vis / f"{names[i]}_src_student_gt.mp4", device)
        parts = [None] * world
        if world > 1:
            dist.all_gather_object(parts, mine)
        else:
            parts = [mine]
        row = {"step": step} | {n: next(p[n] for p in parts if n in p) for n in names}
        row["mean"] = sum(row[n] for n in names) / len(names)
        metrics.append(row)
        if rank == 0:
            (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
            if step > 0:
                common.save_dit(student, out / "checkpoints" / f"student_step_{step}.safetensors")
        common.log(f"eval step {step}: 4-step sample latent MSE to GT mean={row['mean']:.4f}" +
                   ("" if len(names) > 40 else " " + " ".join(f"{n}={row[n]:.4f}" for n in names)))
        common.barrier()
        student.train()

    if 0 in save_at:
        evaluate(0)
    t0 = time.time()
    # Training loop: one pair per rank per step.
    for step in range(1, a.steps + 1):
        cond, x0 = common.make_cond(next(loader), context, device)
        # Random stage of the student's 4-step schedule.
        j = random.randrange(len(sigmas))
        # Run the student from pure noise through stages 0..j-1 (no gradient) to get the stage-j noisy input.
        x_j = common.student_rollout(student, cond, sigmas, x0.shape, j)
        # One differentiable prediction at stage j (gradient checkpointing to save memory).
        x0_gen = common.predict_x0(student, x_j, sigmas[j], cond, grad_ckpt=True)
        loss = F.mse_loss(x0_gen, x0.float())
        loss.backward()
        # All-reduce gradients, clip, and update; returns the gradient norm.
        gn = float(opt.step(a.grad_clip))
        if step % 10 == 0:
            common.log(f"step {step}: loss_gt={loss.item():.5f} j={j} npf={cond.z_f1.shape[2]} grad_norm={gn:.3f} "
                       f"{(time.time() - t0) / 10:.2f}s/it peak_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            t0 = time.time()
        if step in save_at:
            evaluate(step)
    common.log("done")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
