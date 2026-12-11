"""Shared building blocks for the Wan2.1 distillation scripts (14B teacher -> 1.3B student).

Contents: the DistillConfig dataclass and YAML/CLI loader, torch.distributed helpers,
loading of the Wan DiT / VAE / text context, a minimal LoRA wrapper (used as the DMD
"fake" score model), an fp32-master AdamW, sigma schedules for the flow-matching
(rectified-flow) parameterisation, conditioning construction, v / x0 prediction with
classifier-free guidance, the 4-step student sampler and 50-step teacher sampler,
the latent-pair dataset, video visualisation, and atomic checkpoint helpers.
Used by train_cd.py, train_dmd.py and sample.py."""

import argparse
import copy
import gc
import glob
import math
import os
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from pp_paths import MODELS, expand

import diffsynth.models.wan_video_dit as wan_dit
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

# Disable the flash-attn 2 path if the installed flash_attn package has no flash_attn_func.
if wan_dit.FLASH_ATTN_2_AVAILABLE and not hasattr(wan_dit.flash_attn, "flash_attn_func"):
    wan_dit.FLASH_ATTN_2_AVAILABLE = False


@dataclass
class DistillConfig:
    """All distillation hyper-parameters, data/model paths and logging/checkpoint options, with defaults.

Fields are grouped: data, models, sampling grid, optimisation, consistency distillation (cd_*),
DMD (fake_*, dmd_*), and output/logging."""

    latent_cache_dir: str = ""
    cache_start_pair: int = 0
    cache_end_pair: int = -1
    num_val: int = 100
    max_latent_frames: int = 8

    wan_root: str = f"{MODELS}/Wan-AI"
    teacher_model: str = "Wan2.1-T2V-14B"
    student_model: str = "Wan2.1-T2V-1.3B"
    teacher_lora: str = ""
    student_lora: str = ""
    student_init: Optional[str] = None
    prompt: str = ""

    noise_offset: int = 500
    teacher_cfg: float = 3.0
    shift: float = 5.0
    grid_steps: int = 50
    student_steps: int = 4

    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_steps: int = 20000
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True
    seed: int = 0

    cd_skip: int = 1
    target_ema: float = 0.95
    huber_c: float = 0.0

    fake_learning_rate: float = 1e-5
    fake_lora_rank: int = 64
    fake_lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2"
    fake_updates_per_gen: int = 5
    fake_warmup_steps: int = 0
    dmd_sigma_min: float = 0.02
    dmd_sigma_max: float = 0.98
    gt_loss_weight: float = 0.0

    output_path: str = ""
    log_every: int = 10
    vis_every: int = 500
    save_every: int = 1000
    num_vis_samples: int = 4
    resume_from: Optional[str] = None
    max_runtime_minutes: float = 0.0


def load_config(argv=None) -> DistillConfig:
    """Build a DistillConfig from defaults, then an optional YAML file (--config), then CLI overrides.

    Every field gets a --<name> flag; string values are passed through pp_paths.expand.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    for f in fields(DistillConfig):
        if f.type is bool:
            parser.add_argument(f"--{f.name}", type=lambda v: v.lower() in ("1", "true", "yes"), default=None)
        elif f.type in (int, float):
            parser.add_argument(f"--{f.name}", type=f.type, default=None)
        else:
            parser.add_argument(f"--{f.name}", type=str, default=None)
    args = parser.parse_args(argv)

    cfg = DistillConfig()
    types = {f.name: f.type for f in fields(DistillConfig)}
    if args.config:
        with open(args.config) as fh:
            for k, v in (yaml.safe_load(fh) or {}).items():
                if k not in types:
                    print(f"Warning: unknown config key '{k}', ignoring")
                    continue
                if types[k] in (int, float) and isinstance(v, str):
                    v = types[k](v)
                setattr(cfg, k, expand(v))
    for f in fields(cfg):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    for f in fields(cfg):
        setattr(cfg, f.name, expand(getattr(cfg, f.name)))
    return cfg


def setup_distributed():
    """Initialise NCCL if launched under torchrun (RANK set) and bind the local CUDA device.

    Returns (rank, world_size, device); falls back to single-process rank 0 on cuda:0.
    """
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def barrier():
    """Synchronise all ranks if torch.distributed is initialised; otherwise do nothing."""
    if dist.is_initialized():
        dist.barrier()


def is_main():
    """Return True on rank 0 (or when not running distributed)."""
    return not dist.is_initialized() or dist.get_rank() == 0


def log(msg):
    """Print a message (flushed) from the main process only."""
    if is_main():
        print(msg, flush=True)


def staggered(fn):
    """Run fn() on each rank in turn (with a barrier between ranks) and return this rank's result.

    Limits simultaneous model loading; frees cached GPU memory after each load.
    """
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    out = None
    for r in range(world):
        if r == rank:
            out = fn()
            gc.collect()
            torch.cuda.empty_cache()
        barrier()
    return out


def load_dit(model_dir, device, lora_path=None, full_state_path=None):
    """Load a Wan DiT in bfloat16 onto device from diffusion_pytorch_model*.safetensors in model_dir.

    If full_state_path is given its weights are loaded strictly; otherwise, if lora_path is given,
    the LoRA is fused into the weights (alpha=1.0). Returns the DiT module.
    """
    files = sorted(glob.glob(str(Path(model_dir) / "diffusion_pytorch_model*.safetensors")))
    assert files, f"no DiT weights found in {model_dir}"
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=files if len(files) > 1 else files[0])],
        tokenizer_config=None,
        redirect_common_files=False,
    )
    dit = pipe.dit
    # Flags set on the DiT after loading: it takes the extra y conditioning latents and
    # concatenates the clean first frame as extra tokens, without the VAE-embedding input.
    dit.has_image_input = True
    dit.use_token_concat = True
    dit.require_vae_embedding = False

    # A full state dict takes priority over a LoRA; at most one of the two is applied.
    if full_state_path:
        dit.load_state_dict(load_file(full_state_path, device=str(device)), strict=True)
        log(f"Loaded full DiT weights from {full_state_path}")
    elif lora_path:
        pipe.load_lora(dit, lora_path, alpha=1.0)
        log(f"Fused LoRA {lora_path} into {Path(model_dir).name}")
    return dit


def encode_prompt(pipe, prompt):
    """Tokenise and encode a text prompt with the pipeline's T5 encoder, zeroing padded positions."""
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        emb = pipe.text_encoder(ids, mask)
    # Zero the embeddings beyond each prompt's true token length.
    for i, v in enumerate(seq_lens):
        emb[i, v:] = 0
    return emb


def load_vae_and_context(model_dir, prompt, device):
    """Load the Wan VAE and T5 encoder from model_dir, encode the prompt, then drop the text encoder.

    Returns (vae, context) with context in bfloat16; an empty prompt gives an all-zero (1, 256, 4096) context.
    """
    model_dir = Path(model_dir)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=str(model_dir / "Wan2.1_VAE.pth")),
            ModelConfig(path=str(model_dir / "models_t5_umt5-xxl-enc-bf16.pth")),
        ],
        tokenizer_config=ModelConfig(path=str(model_dir / "google" / "umt5-xxl")),
        redirect_common_files=False,
    )
    context = encode_prompt(pipe, prompt) if prompt else torch.zeros(1, 256, 4096, device=device)
    vae = pipe.vae
    # Release the text encoder and tokenizer; only the precomputed context is kept.
    pipe.text_encoder = None
    pipe.tokenizer = None
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return vae, context.to(device=device, dtype=torch.bfloat16)


class LoRALinear(nn.Module):
    """Wraps an nn.Linear with a switchable low-rank update (x @ A^T @ B^T) added to the base output.

B is zero-initialised, and the adapter is disabled by default (enabled=False)."""


    def __init__(self, base: nn.Linear, rank: int):
        """Create lora_A (rank x in) and lora_B (out x rank) on the base weight's dtype/device."""
        super().__init__()
        self.base = base
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=w.dtype, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=w.dtype, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = False

    def forward(self, x):
        """Apply the base linear, plus the low-rank term when self.enabled is True."""
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.lora_A.t()) @ self.lora_B.t()
        return out


def inject_lora(model, target_modules, rank):
    """Replace every nn.Linear whose name ends with one of the comma-separated target suffixes by a LoRALinear.

    Returns the list of new LoRALinear modules.
    """
    suffixes = ["." + t.strip() for t in target_modules.split(",")]
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and any(n.endswith(s) for s in suffixes)]
    wrapped = []
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        lora = LoRALinear(getattr(parent, child), rank)
        setattr(parent, child, lora)
        wrapped.append(lora)
    return wrapped


def set_lora_enabled(loras, enabled):
    """Turn the LoRA branch on or off for every module in loras."""
    for m in loras:
        m.enabled = enabled


def lora_state_dict(model):
    """Return CPU copies of all parameters whose name contains "lora_"."""
    return {k: v.detach().cpu() for k, v in model.named_parameters() if "lora_" in k}


def make_ema(model):
    """Return a frozen deep copy of model to be used as an EMA / target network."""
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, master_params, decay):
    """In place: ema = decay * ema + (1 - decay) * master, computed in fp32 and cast back to the EMA dtype.

    Assumes ema.parameters() and master_params are in the same order.
    """
    for e, m in zip(ema.parameters(), master_params):
        e.copy_((e.float() * decay + m * (1 - decay)).to(e.dtype))


class MasterAdamW:
    """AdamW that keeps fp32 master copies of the trainable (e.g. bf16) parameters.

Gradients are cast to fp32, averaged across ranks in buckets, optionally clipped, applied to the
master weights, and the updated values are copied back into the model parameters."""


    def __init__(self, params, lr, weight_decay=0.0, betas=(0.9, 0.999), bucket_mb=256):
        """Collect trainable params, create fp32 master copies and the AdamW optimiser; bucket_mb sets the all-reduce bucket size."""
        self.params = [p for p in params if p.requires_grad]
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, betas=betas)
        self.bucket_numel = bucket_mb * 1024 * 1024 // 4

    def _allreduce(self, grads):
        """Average the given fp32 gradients across ranks in place, flattened into buckets of ~bucket_mb."""
        world = dist.get_world_size() if dist.is_initialized() else 1
        if world == 1:
            return
        # Sentinel None flushes the final partial bucket.
        bucket = []
        numel = 0
        for g in grads + [None]:
            if g is not None:
                bucket.append(g)
                numel += g.numel()
            if bucket and (g is None or numel >= self.bucket_numel):
                flat = torch.cat([b.view(-1) for b in bucket])
                dist.all_reduce(flat)
                flat /= world
                offset = 0
                for b in bucket:
                    b.copy_(flat[offset:offset + b.numel()].view_as(b))
                    offset += b.numel()
                bucket, numel = [], 0

    def step(self, grad_clip=None):
        """Run one optimiser step; returns the pre-clip gradient norm (or None if grad_clip is falsy).

        Missing gradients are treated as zero; model .grad fields are cleared.
        """
        grads = []
        for p, m in zip(self.params, self.master):
            g = p.grad.float() if p.grad is not None else torch.zeros_like(m)
            p.grad = None
            m.grad = g
            grads.append(g)
        self._allreduce(grads)
        norm = torch.nn.utils.clip_grad_norm_(self.master, grad_clip) if grad_clip else None
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                p.copy_(m)
        return norm

    def zero_grad(self):
        """Clear the model parameters' gradients."""
        for p in self.params:
            p.grad = None

    def state_dict(self):
        """Return the AdamW state plus CPU copies of the fp32 master weights."""
        return {"opt": self.opt.state_dict(), "master": [m.detach().cpu() for m in self.master]}

    def load_state_dict(self, state):
        """Restore master weights (also copied into the model parameters) and the AdamW state."""
        with torch.no_grad():
            for p, m, saved in zip(self.params, self.master, state["master"]):
                m.copy_(saved)
                p.copy_(saved)
        self.opt.load_state_dict(state["opt"])


def shift_sigma(sigma, shift):
    """Apply the timestep shift: shift * sigma / (1 + (shift - 1) * sigma)."""
    return shift * sigma / (1 + (shift - 1) * sigma)


def make_grid(num_steps, shift):
    """Return num_steps + 1 shifted sigmas going from 1.0 (pure noise) down to 0.0."""
    return shift_sigma(torch.linspace(1.0, 0.0, num_steps + 1), shift)


def student_sigmas(grid, num_steps):
    """Pick num_steps evenly spaced entries of the sigma grid (excluding the final 0) as the student's step schedule."""
    idx = torch.linspace(0, len(grid) - 1, num_steps + 1).round().long()[:-1]
    return grid[idx]


def _bcast(sigma, x):
    """Convert sigma (scalar, float or tensor) to a float32 tensor shaped (B, 1, ..., 1) to broadcast against x."""
    if not torch.is_tensor(sigma):
        sigma = torch.tensor(sigma)
    sigma = sigma.to(device=x.device, dtype=torch.float32).reshape(-1)
    return sigma.view(-1, *([1] * (x.dim() - 1)))


def add_noise(x0, noise, sigma):
    """Flow-matching interpolation: (1 - sigma) * x0 + sigma * noise, returned in x0's dtype."""
    s = _bcast(sigma, x0)
    return ((1 - s) * x0.float() + s * noise.float()).to(x0.dtype)


@dataclass
class Cond:
    """Conditioning bundle: y (source-video latents), z_f1 (clean first proxy latent frame), noise_f1 (noise for it) and text context."""

    y: torch.Tensor
    z_f1: torch.Tensor
    noise_f1: torch.Tensor
    context: torch.Tensor


def make_cond(batch, context, device):
    """Move a dataset batch to the device and build a Cond.

    batch["x"] (proxy latents) is split into its first latent frame (z_f1, conditioning) and the
    remaining frames (returned as the x0 target); batch["y"] (source latents) is passed through as y.
    """
    x0 = batch["x"].to(device=device, dtype=torch.bfloat16)
    y = batch["y"].to(device=device, dtype=torch.bfloat16)
    z_f1 = x0[:, :, :1]
    cond = Cond(y=y, z_f1=z_f1, noise_f1=torch.randn_like(z_f1), context=context.expand(x0.shape[0], -1, -1))
    return cond, x0[:, :, 1:]


def predict_v(dit, x_tail, sigma, cond: Cond, cfg=1.0, noise_offset=500, grad_ckpt=False):
    """Predict the velocity for the noisy tail latents x_tail at the given sigma with the DiT.

    The (re-noised) first frame is prepended before the forward pass and its output dropped. If cfg != 1,
    a second unconditional pass (y zeroed, no clean frame) is run and combined as v_u + cfg * (v - v_u).
    """
    B = x_tail.shape[0]
    sigma = _bcast(sigma, x_tail).view(-1).expand(B)
    t = sigma * 1000.0
    # The first (conditioning) frame is noised less than the rest: its timestep is lowered by noise_offset (min 0).
    t_f1 = (t - noise_offset).clamp(min=0.0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Re-noise the first-frame latent at its own (shifted-down) timestep, then prepend it to the tail.
        f1 = add_noise(cond.z_f1, cond.noise_f1, t_f1 / 1000.0)
        v = dit(
            x=torch.cat([f1, x_tail], dim=2),
            timestep=t,
            context=cond.context,
            y=cond.y,
            clip_feature=None,
            num_clean_x_frames=1,
            frame1_timestep=t_f1,
            use_gradient_checkpointing=grad_ckpt,
        )[:, :, 1:]
        # Classifier-free guidance: unconditional branch drops y and the clean first-frame flag.
        if cfg != 1.0:
            f1_u = add_noise(cond.z_f1, cond.noise_f1, sigma)
            v_u = dit(
                x=torch.cat([f1_u, x_tail], dim=2),
                timestep=t,
                context=cond.context,
                y=torch.zeros_like(cond.y),
                clip_feature=None,
                num_clean_x_frames=0,
                frame1_timestep=t,
                use_gradient_checkpointing=grad_ckpt,
            )[:, :, 1:]
            v = v_u + cfg * (v - v_u)
    return v


def predict_x0(dit, x_tail, sigma, cond: Cond, cfg=1.0, noise_offset=500, grad_ckpt=False):
    """Convert the predicted velocity to a clean-latent estimate: x0 = x - sigma * v (computed in fp32)."""
    v = predict_v(dit, x_tail, sigma, cond, cfg, noise_offset, grad_ckpt)
    return x_tail.float() - _bcast(sigma, x_tail) * v.float()


@torch.no_grad()
def student_rollout(dit, cond, sigmas, shape, stop_at, noise_offset=500):
    """From fresh noise, run the first stop_at student steps (predict x0, re-noise to the next sigma) and return the noisy latent at sigmas[stop_at]."""
    x = torch.randn(shape, device=cond.y.device, dtype=torch.bfloat16)
    for i in range(stop_at):
        x0 = predict_x0(dit, x, sigmas[i], cond, noise_offset=noise_offset)
        x = add_noise(x0, torch.randn_like(x0), sigmas[i + 1]).to(torch.bfloat16)
    return x


@torch.no_grad()
def student_sample(dit, cond, sigmas, shape, noise_offset=500):
    """Full few-step student generation: roll out to the last sigma, then return the final x0 prediction."""
    x = student_rollout(dit, cond, sigmas, shape, len(sigmas) - 1, noise_offset)
    return predict_x0(dit, x, sigmas[-1], cond, noise_offset=noise_offset)


@torch.no_grad()
def teacher_sample(dit, cond, grid, shape, cfg, noise_offset=500):
    """Euler integration of the teacher velocity over the whole sigma grid (with CFG scale cfg); returns the final latent in fp32."""
    x = torch.randn(shape, device=cond.y.device, dtype=torch.bfloat16)
    for i in range(len(grid) - 1):
        v = predict_v(dit, x, grid[i], cond, cfg, noise_offset)
        x = (x.float() + (grid[i + 1] - grid[i]) * v.float()).to(torch.bfloat16)
    return x.float()


def split_train_val(cache_dir, start_pair, end_pair, num_val=100):
    """List latent-pair .pt files in cache_dir and split them into (train, val) paths.

    With end_pair <= 0 all training.*.pt (or pair_*.pt) files are used; otherwise indices start_pair..end_pair
    are looked up under the supported name patterns. Validation is a fixed (seed 42) random subset of
    size min(num_val, n // 2).
    """
    root = Path(cache_dir)
    if end_pair <= 0:
        all_files = sorted(root.glob("training.*.pt")) or sorted(root.glob("pair_*.pt"))
    else:
        all_files = []
        for i in range(start_pair, end_pair + 1):
            for name in (f"training.{i:05d}.pt", f"pair_{i:06d}.pt", f"pair_{i:04d}.pt"):
                if (root / name).is_file():
                    all_files.append(root / name)
                    break
    n = len(all_files)
    if n == 0:
        return [], []
    num_val = min(num_val, n // 2)
    # Fixed seed so the validation split is identical across runs.
    perm = np.random.RandomState(42).permutation(n)
    val_idx = set(perm[:num_val].tolist())
    val = [all_files[i] for i in sorted(val_idx)]
    train = [all_files[i] for i in range(n) if i not in val_idx]
    return train, val


class LatentPairDataset(Dataset):
    """Dataset of cached latent pairs: "x" = proxy-video latents, "y" = source-video latents, both (C, T, H, W)."""


    def __init__(self, paths, max_latent_frames=8):
        """Store the file list and the maximum number of latent frames to keep."""
        self.paths = list(paths)
        self.max_latent_frames = max_latent_frames

    def __len__(self):
        """Number of cached pairs."""
        return len(self.paths)

    def __getitem__(self, idx):
        """Load one .pt file, drop a leading batch dim if present, and crop both latents to max_latent_frames."""
        data = torch.load(self.paths[idx], map_location="cpu")
        zp = data["z_proxy_list"][0] if "z_proxy_list" in data else data["z_proxy"]
        zs = data["z_source"]
        zp = zp.squeeze(0) if zp.dim() == 5 else zp
        zs = zs.squeeze(0) if zs.dim() == 5 else zs
        if self.max_latent_frames > 0:
            zp = zp[:, :self.max_latent_frames]
            zs = zs[:, :self.max_latent_frames]
        return {"x": zp, "y": zs}


def infinite_loader(dataset, seed, batch_size=1, num_workers=2):
    """Yield batches forever, reshuffling each epoch (DistributedSampler when distributed, RandomSampler otherwise)."""
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, seed=seed) \
        if dist.is_initialized() else torch.utils.data.RandomSampler(dataset)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    epoch = 0
    while True:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def _to_uint8(video):
    """Convert a (C, T, H, W) video in [-1, 1] to a (T, H, W, C) uint8 array."""
    video = video.permute(1, 2, 3, 0).numpy()
    return (((video + 1) / 2).clip(0, 1) * 255).astype(np.uint8)


def write_mp4(frames, path, fps=8):
    """Encode (T, H, W, 3) uint8 frames to an H.264 mp4 by piping raw RGB into the ffmpeg CLI."""
    T, H, W, _ = frames.shape
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)]
    # Stream raw frames to ffmpeg over stdin (output is silenced).
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    proc.wait()


@torch.no_grad()
def decode(vae, latents, device):
    """Decode latents to pixel videos with the VAE under bf16 autocast; returns a float CPU tensor."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return vae.decode(latents.to(torch.bfloat16), device=device).float().cpu()


@torch.no_grad()
def save_comparison(vae, cond, columns, path, device):
    """Write a side-by-side mp4: decoded source video followed by one decoded video per entry in columns.

    Each column (tail latents) gets the clean first frame prepended; clips are truncated to the shortest length.
    """
    videos = [decode(vae, cond.y, device)[0]]
    for tail in columns:
        full = torch.cat([cond.z_f1.float(), tail.float()], dim=2)
        videos.append(decode(vae, full, device)[0])
    frames = [_to_uint8(v) for v in videos]
    # Trim to the shortest clip and tile the clips horizontally.
    T = min(f.shape[0] for f in frames)
    write_mp4(np.concatenate([f[:T] for f in frames], axis=2), path)


def save_dit(dit, path):
    """Atomically save the DiT state dict as bfloat16 safetensors (write to .tmp, then os.replace)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp"
    save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in dit.state_dict().items()}, tmp)
    os.replace(tmp, path)


def save_state(state, path):
    """Atomically torch.save a training-state object (write to .tmp, then os.replace)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def state_path(cfg):
    """Path of the rolling resume file <output_path>/checkpoints/training_state_latest.pt."""
    return Path(cfg.output_path) / "checkpoints" / "training_state_latest.pt"


def done_path(cfg):
    """Path of the <output_path>/DONE marker written when training finishes."""
    return Path(cfg.output_path) / "DONE"


def resolve_resume(cfg):
    """Return cfg.resume_from if set, else the latest training-state file if it exists, else None."""
    if cfg.resume_from:
        return cfg.resume_from
    path = state_path(cfg)
    return str(path) if path.is_file() else None


def time_is_up(start_time, max_minutes):
    """Return True when max_minutes > 0 and that wall-clock budget has elapsed; rank 0's decision is broadcast to all ranks."""
    up = torch.tensor(float(max_minutes > 0 and time.time() - start_time > max_minutes * 60), device="cuda")
    if dist.is_initialized():
        dist.broadcast(up, 0)
    return bool(up.item())
