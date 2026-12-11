"""Consistency-distillation training of the 1.3B student from the 14B teacher.

Each step draws a random grid index n, noises the ground-truth latent to sigma_n, takes one (or
cd_skip) CFG-guided teacher Euler step to sigma_next, and trains the student's x0 prediction at
(x_n, sigma_n) to match the x0 prediction of an EMA target network (or of the Euler result when
the step reaches the end of the grid) at (x_next, sigma_next). Supports bf16 weights with fp32
master AdamW, multi-GPU, periodic validation videos, resumable checkpoints and a wall-clock budget
after which the job exits to be requeued. Launch with torchrun and --config <yaml>."""

import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distillation.common import (
    LatentPairDataset, MasterAdamW, add_noise, barrier, done_path, infinite_loader, is_main, load_config, load_dit,
    load_vae_and_context, log, make_cond, make_ema, make_grid, predict_v, predict_x0, resolve_resume,
    save_comparison, save_dit, save_state, setup_distributed, split_train_val, staggered, state_path,
    student_sample, student_sigmas, time_is_up, update_ema,
)


def consistency_loss(pred, target, huber_c):
    """Huber-style loss sqrt(d^2 + c^2) - c when huber_c > 0, otherwise plain MSE between pred and target."""
    if huber_c > 0:
        return (torch.sqrt((pred - target) ** 2 + huber_c ** 2) - huber_c).mean()
    return torch.nn.functional.mse_loss(pred, target)


def main():
    """Run the consistency-distillation loop (setup, resume, train, log, visualise, checkpoint)."""
    start_time = time.time()
    cfg = load_config()
    rank, world, device = setup_distributed()
    torch.manual_seed(cfg.seed + rank)
    random.seed(cfg.seed + rank)
    out = Path(cfg.output_path)
    log(f"Config: {cfg}")

    # Cached latent pairs: held-out validation split + infinite shuffled training loader.
    train_paths, val_paths = split_train_val(cfg.latent_cache_dir, cfg.cache_start_pair, cfg.cache_end_pair, cfg.num_val)
    log(f"Data: {len(train_paths)} train, {len(val_paths)} val")
    loader = infinite_loader(LatentPairDataset(train_paths, cfg.max_latent_frames), seed=cfg.seed)

    wan = Path(cfg.wan_root)
    # Teacher is frozen; student is fully trainable; loads are staggered across ranks to limit peak memory.
    teacher = staggered(lambda: load_dit(wan / cfg.teacher_model, device, lora_path=cfg.teacher_lora))
    teacher.requires_grad_(False).eval()
    student = staggered(lambda: load_dit(wan / cfg.student_model, device, lora_path=cfg.student_lora,
                                         full_state_path=cfg.student_init))
    student.requires_grad_(True).train()
    vae, context = staggered(lambda: load_vae_and_context(wan / cfg.student_model, cfg.prompt, device))

    opt = MasterAdamW(student.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    # Target network for the consistency target: an EMA copy of the student, or the student itself if target_ema <= 0.
    target_net = make_ema(student) if cfg.target_ema > 0 else student
    log(f"Student trainable params: {sum(p.numel() for p in opt.params):,}")

    step = 0
    # Resume optimiser (and EMA) state and step counter from an explicit path or the latest saved state.
    resume = resolve_resume(cfg)
    if resume:
        state = torch.load(resume, map_location="cpu")
        opt.load_state_dict(state["opt"])
        if cfg.target_ema > 0:
            target_net.load_state_dict(state["ema"])
        step = state["step"]
        del state
        log(f"Resumed from {resume} at step {step}")

    def save_checkpoint(save_student):
        """Save (on rank 0) the training state, plus the student weights when save_student is True; then barrier."""
        if is_main():
            if save_student:
                save_dit(student, out / "checkpoints" / f"student_step_{step}.safetensors")
            state = {"step": step, "opt": opt.state_dict()}
            if cfg.target_ema > 0:
                state["ema"] = target_net.state_dict()
            save_state(state, state_path(cfg))
            log(f"Saved checkpoint at step {step}")
        barrier()

    grid = make_grid(cfg.grid_steps, cfg.shift)
    sigmas = student_sigmas(grid, cfg.student_steps)
    log(f"Student sigmas: {sigmas.tolist()}")
    writer = SummaryWriter(out / "logs") if is_main() else None

    t0 = time.time()
    while step < cfg.max_steps:
        cond, x0 = make_cond(next(loader), context, device)

        # Pick a random grid position and the position cd_skip steps further along (clamped to the end).
        n = random.randrange(cfg.grid_steps)
        n_next = min(n + cfg.cd_skip, cfg.grid_steps)
        s, s_next = grid[n], grid[n_next]
        # Noisy sample at sigma_n built from the ground-truth latent.
        x_n = add_noise(x0, torch.randn_like(x0), s)

        with torch.no_grad():
            # One teacher Euler step from sigma_n to sigma_next (with CFG), then the consistency target.
            v = predict_v(teacher, x_n, s, cond, cfg.teacher_cfg, cfg.noise_offset)
            x_next = (x_n.float() + (s_next - s) * v.float()).to(torch.bfloat16)
            # At the end of the grid the target is the Euler result itself (sigma = 0); otherwise the target network's x0 prediction.
            if n_next == cfg.grid_steps:
                target = x_next.float()
            else:
                target = predict_x0(target_net, x_next, s_next, cond, noise_offset=cfg.noise_offset)

        pred = predict_x0(student, x_n, s, cond, noise_offset=cfg.noise_offset, grad_ckpt=cfg.gradient_checkpointing)
        loss = consistency_loss(pred, target, cfg.huber_c)
        loss.backward()
        grad_norm = opt.step(cfg.grad_clip)
        if cfg.target_ema > 0:
            # EMA of the fp32 master weights.
            update_ema(target_net, opt.master, cfg.target_ema)
        step += 1

        if step % cfg.log_every == 0 and is_main():
            dt = (time.time() - t0) / cfg.log_every
            t0 = time.time()
            log(f"step {step}: loss={loss.item():.5f} grad_norm={float(grad_norm):.3f} sigma={float(s):.3f} {dt:.2f}s/it "
                f"peak_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
            writer.add_scalar("cd/loss", loss.item(), step)
            writer.add_scalar("cd/grad_norm", float(grad_norm), step)

        if step % cfg.vis_every == 0 and is_main():
            vis_dir = out / "vis" / f"step_{step}"
            vis_dir.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(val_paths[:cfg.num_vis_samples]):
                batch = {k: v.unsqueeze(0) for k, v in LatentPairDataset([path], cfg.max_latent_frames)[0].items()}
                vcond, vx0 = make_cond(batch, context, device)
                gen = student_sample(student, vcond, sigmas, vx0.shape, cfg.noise_offset)
                save_comparison(vae, vcond, [gen, vx0], vis_dir / f"val_{i:02d}_src_student_gt.mp4", device)
            log(f"Saved visualizations to {vis_dir}")

        # Save on schedule or when the time budget runs out; student weights are only exported on scheduled saves.
        scheduled = step % cfg.save_every == 0 or step == cfg.max_steps
        out_of_time = time_is_up(start_time, cfg.max_runtime_minutes)
        if scheduled or out_of_time:
            save_checkpoint(save_student=scheduled)
        # Exit early (without writing DONE) so an external scheduler can requeue and resume.
        if out_of_time and step < cfg.max_steps:
            log(f"Time budget of {cfg.max_runtime_minutes:.0f} min reached at step {step}, exiting to be requeued")
            return

    if is_main():
        done_path(cfg).touch()
        log(f"Training finished at step {step}")


if __name__ == "__main__":
    main()
