"""Encode training pairs to VAE latents (the cache read by training).

Reads <data_dir>/manifest.tsv (rows starting with 'pair_') and for every sample encodes rgb.mp4 (source) and proxy.mp4 (rendered tetra proxy) with
the Wan2.1 VAE (num_frames frames, res x res), then saves pair_XXXX.pt containing z_source, z_proxy and metadata (query pixels, layout, clip id, ...)
to <output_dir>. Work can be split over SLURM array tasks (--task_id / --num_tasks); existing outputs are skipped so it is resumable.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

TRAINER_REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, TRAINER_REPO)
from pp_paths import MODELS
VAE_PATH = str(Path(MODELS) / "Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline


def load_vae(device):
    """Load only the Wan2.1 VAE (bf16, no tokenizer) as a pipeline on `device`."""
    pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                            model_configs=[ModelConfig(path=VAE_PATH)],
                                            tokenizer_config=None, redirect_common_files=False)
    return pipe


@torch.no_grad()
def read_video(path):
    """Decode an mp4 with ffmpeg (single-threaded) into a uint8 array (T, H, W, 3)."""
    gen = imageio_ffmpeg.read_frames(str(path), input_params=["-threads", "1"], output_params=["-threads", "1"])
    meta = next(gen)
    w, h = meta["size"]
    return np.stack([np.frombuffer(f, np.uint8).reshape(h, w, 3) for f in gen])


def encode(pipe, path, num_frames, res):
    """VAE-encode the first num_frames frames of a video (must be res x res) to a float latent on CPU of shape (1, C, T', H', W')."""
    frames = read_video(path)
    if len(frames) < num_frames:
        raise ValueError(f"{path}: {len(frames)} frames < {num_frames}")
    frames = frames[:num_frames]
    if frames.shape[1:3] != (res, res):
        raise ValueError(f"{path}: frames are {frames.shape[1:3]}, expected {res}x{res}")
    # Scale uint8 [0, 255] to [-1, 1] and reorder to (1, C, T, H, W) for the VAE.
    x = torch.from_numpy(frames).float().div(127.5).sub(1).permute(3, 0, 1, 2)[None]
    return pipe.vae.encode(x.to(torch.bfloat16), device=pipe.device).float().cpu()


def main():
    """Encode every pair of this task's shard, writing each .pt atomically (temp file then rename) and reporting progress / failures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--task_id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N manifest rows (testing)")
    args = ap.parse_args()

    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.reader(open(data_dir / "manifest.tsv"), delimiter="\t") if r and r[0].startswith("pair_")]
    if args.limit:
        rows = rows[:args.limit]
    # Round-robin sharding across array tasks.
    rows = rows[args.task_id::args.num_tasks]
    todo = [r for r in rows if not (out / f"{r[0]}.pt").exists()]
    print(f"task {args.task_id}/{args.num_tasks}: {len(rows)} pairs, {len(rows) - len(todo)} done already", flush=True)
    if not todo:
        return

    torch.set_num_threads(4)
    pipe = load_vae("cuda")
    t0, ok, bad = time.time(), 0, 0
    for i, (pair, sample_id, *_rest) in enumerate(todo):
        if (out / f"{pair}.pt").exists():
            continue
        sdir = data_dir / "samples" / sample_id
        try:
            # Per-sample metadata written when the proxy video was generated (query pixels, layout, start frame...).
            meta = json.loads((sdir / "proxy.json").read_text())
            z_source = encode(pipe, sdir / "rgb.mp4", args.num_frames, args.res)
            z_proxy = encode(pipe, sdir / "proxy.mp4", args.num_frames, args.res)
            item = {
                "z_source": z_source, "z_proxy": z_proxy,
                "num_frames": args.num_frames, "height": args.res, "width": args.res,
                "prompt_frame_id": int(meta["start_frame"]),
                "prompt_pixels": [list(q["pixel_xy"]) for q in meta["queries"]],
                "clip": meta["clip_id"], "sample_id": sample_id, "subset": _rest[1] if len(_rest) > 1 else None,
                "layout": meta["layout"], "num_queries": int(meta["num_queries"]),
                "latent_dot_radius": float(meta["dot_radius"]), "style": meta["style"],
                "blob_sigma": float(meta["blob_sigma"]),
            }
            # Atomic write: save to a temp file, then rename, so interrupted runs never leave partial .pt files.
            tmp = out / f".{pair}.pt.tmp"
            torch.save(item, tmp)
            os.replace(tmp, out / f"{pair}.pt")
            ok += 1
        except Exception as e:
            bad += 1
            print(f"FAILED {pair} {sample_id}: {e}", flush=True)
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"  {i + 1}/{len(todo)} encoded ({ok} ok, {bad} failed), {el / (i + 1):.2f} s/pair, "
                  f"~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
