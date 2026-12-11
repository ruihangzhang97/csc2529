#!/usr/bin/env python3
"""Build the multi-tetra proxy training set from rendered clips.

For clips selected from proxypose.dataset (via the mapping TSV, balanced across subsets), makes --sets-per-clip random samples each: a random start window, a random layout and query count, and tetra tracks rendered with generate_multi_tetra_proxy. Per sample it writes rgb.mp4, proxy.mp4 and proxy.json under <out>/samples/<clip>_<set>/. With --latent-res > 0 it also renders the proxy at that square resolution and saves Wan2.1 VAE latents (z_source, z_proxy, prompt pixels and metadata) to <out>/cache.<res>.<frames>f/pair_NNNNNN.pt. A per-task manifest.NNN.tsv lists finished pairs; existing outputs are skipped, so the job is resumable.

Work is sharded with --task-id/--num-tasks (Slurm array friendly). Requires pp_paths (MODELS, TRAIN_DATA); latents need CUDA and diffsynth.

Usage: python build_multi_tetra_dataset.py --out DIR [--num-clips 600] [--sets-per-clip 2] [--latent-res 256] [--task-id I --num-tasks N]
(see run_build_multi_tetra.sh)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_multi_tetra_proxy as mt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pp_paths import MODELS, TRAIN_DATA

DATASET = Path(TRAIN_DATA) / "proxypose.dataset"
MAPPING = Path(TRAIN_DATA) / "proxypose.dataset.mapping.tsv"
VAE_PATH = Path(MODELS) / "Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"


def select_clips(num_clips, subsets, seed):
    """Return up to num_clips (clip_id, "<parent>/<subset>", source) tuples from the mapping TSV whose subset key matches one of `subsets`, shuffled per subset and interleaved round-robin."""
    by_subset = {}
    for line in MAPPING.read_text().splitlines():
        src, cid = line.split("\t")
        parts = src.split("/")
        key = f"{parts[-3]}/{parts[-2]}"
        if any(key == s or key.startswith(s + "/") or s == parts[-3] for s in subsets):
            by_subset.setdefault(key, []).append((cid, key, src))
    rng = np.random.default_rng(seed)
    pools = [[v[i] for i in rng.permutation(len(v))] for _, v in sorted(by_subset.items())]
    clips = []
    while len(clips) < num_clips and any(pools):
        for p in pools:
            if p and len(clips) < num_clips:
                clips.append(p.pop())
    return clips


def make_sample(clip_id, rng, args):
    """Create one training sample for a clip: random layout/query count/start frame, queries, tetra tracks, colors, rendered proxy frames and a JSON record.
    Returns (rgb crop of the source video, proxy frames, record, render_args for re-rendering), or None if no start frame in 20 tries allowed query sampling.
    """
    input_dir = DATASET / clip_id
    clip = mt.load_clip(input_dir)
    F = min(args.num_frames, clip["num_frames"])
    tetra_px = args.tetra_size * clip["resolution"][1]
    layout = rng.choice(["spread", "same_object", "grid"], p=args.layout_probs)
    num_queries = int(rng.integers(args.min_queries, args.max_queries + 1))
    for _ in range(20):
        start = int(rng.integers(0, clip["num_frames"] - F + 1))
        depth, masks = mt.load_start_frame(input_dir, clip, start)
        try:
            queries = mt.sample_queries(depth, masks, num_queries, rng, layout, tetra_px,
                                        args.spacing, args.bg_prob)
            break
        except ValueError:
            continue
    else:
        return None
    T_proxy, corners, _ = mt.compute_tetra_tracks(clip, queries, start, F, args.tetra_size)
    colors = mt.assign_colors(queries["pixel"].astype(np.float64), rng, args.palette_size,
                              tetra_px)
    frames = mt.render_tetra_frames(corners, colors, clip["K"], clip["resolution"],
                                    args.dot_radius, args.corner_code)
    corners_2d, _ = mt.project(corners, clip["K"])
    crowding = mt.crowding_per_frame(corners_2d, tetra_px)
    render_args = (corners, colors, clip["K"])
    rgb = np.stack(imageio.mimread(str(input_dir / "0000.rgb.mp4"), memtest=False))
    rgb = rgb[start:start + F, ..., :3]
    record = {
        "clip_id": clip_id, "source_video": str(input_dir / "0000.rgb.mp4"),
        "start_frame": start, "num_frames": F, "layout": queries["layout"],
        "requested_queries": num_queries, "num_queries": len(colors),
        "tetra_size": args.tetra_size, "dot_radius": args.dot_radius,
        "corner_code": args.corner_code, "intrinsics": clip["K"].tolist(),
        "resolution": list(clip["resolution"]),
        "camera_convention": "blender (x right, y up, looking down -z); pixel centers at +0.5",
        "tetra_vertices_local": mt.TETRA_VERTS.tolist(),
        "queries": [{
            "pixel_xy": queries["pixel"][q].tolist(),
            "object_id": int(clip["object_ids"][o]) if o >= 0 else 0,
            "depth": float(queries["depth"][q]),
            "color_rgb": colors[q].tolist(),
        } for q, o in enumerate(queries["owner"])],
        "T_cam_proxy": T_proxy.round(6).tolist(),
        "corners_2d": np.nan_to_num(corners_2d, nan=-1e4).round(3).tolist(),
        "crowding": crowding.round(3).tolist(),
    }
    return rgb, frames, record, render_args


def load_vae():
    """Load the Wan2.1 VAE from VAE_PATH onto CUDA in bf16 eval mode (non-strict state dict load)."""
    import torch
    from diffsynth.models.wan_video_vae import WanVideoVAE
    vae = WanVideoVAE()
    sd = torch.load(VAE_PATH, map_location="cpu", weights_only=False)
    sd = sd.get("model_state", sd)
    vae.load_state_dict({"model." + k: v for k, v in sd.items()}, strict=False)
    return vae.to(device="cuda", dtype=torch.bfloat16).eval()


def render_at(render_args, res, dot_radius, corner_code):
    """Re-render the proxy frames at a square resolution res by scaling the intrinsics by res / image height (2 * cy)."""
    corners, colors, K = render_args
    s = res / (2 * K[3])
    return mt.render_tetra_frames(corners, colors, K * s, (res, res), dot_radius, corner_code)


def encode(vae, frames, res):
    """Resize frames to res x res if needed (bilinear) and encode them with the VAE; returns the latent tensor on CPU as float32."""
    import torch
    if frames.shape[1] != res:
        frames = np.stack([np.asarray(Image.fromarray(f).resize((res, res), Image.BILINEAR))
                           for f in frames])
    x = torch.from_numpy(frames).float().div(127.5).sub(1).permute(3, 0, 1, 2)[None]
    with torch.no_grad():
        z = vae.encode(x.to(torch.bfloat16), device="cuda")
    return z.float().cpu()


def main():
    """CLI entry: select clips, shard the (clip, set) jobs across tasks, write samples, optional latents and the manifest."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-clips", type=int, default=600)
    ap.add_argument("--subsets", nargs="+", default=["multi"],
                    help="mapping subsets, e.g. multi, single, multi/camera.motion")
    ap.add_argument("--sets-per-clip", type=int, default=2)
    ap.add_argument("--min-queries", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=24)
    ap.add_argument("--layout-probs", type=float, nargs=3, default=[0.5, 0.3, 0.2],
                    help="spread / same_object / grid")
    ap.add_argument("--num-frames", type=int, default=49)
    ap.add_argument("--tetra-size", type=float, default=0.07)
    ap.add_argument("--spacing", type=float, default=1.25)
    ap.add_argument("--dot-radius", type=float, default=3.0)
    ap.add_argument("--corner-code", choices=("uniform", "marked"), default="uniform")
    ap.add_argument("--palette-size", type=int, default=24)
    ap.add_argument("--bg-prob", type=float, default=0.5)
    ap.add_argument("--latent-res", type=int, default=0, help="0 = no latents")
    ap.add_argument("--latent-dot-radius", type=float, default=2.0,
                    help="dot radius (px) of the proxy rendered at --latent-res")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0,
                    help="only build the first N pairs (e.g. an overfit subset)")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    args = ap.parse_args()

    clips = select_clips(args.num_clips, args.subsets, args.seed)
    jobs = [(ci, s) for ci in range(len(clips)) for s in range(args.sets_per_clip)]
    if args.limit > 0:
        jobs = jobs[:args.limit]
    mine = jobs[args.task_id::args.num_tasks]
    (args.out / "samples").mkdir(parents=True, exist_ok=True)
    # Only task 0 writes the shared config.
    if args.task_id == 0:
        (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=1))
    lat_dir = args.out / f"cache.{args.latent_res}.{args.num_frames}f"
    vae = None
    if args.latent_res:
        lat_dir.mkdir(parents=True, exist_ok=True)
        vae = load_vae()
    manifest = open(args.out / f"manifest.{args.task_id:03d}.tsv", "a")
    print(f"task {args.task_id}/{args.num_tasks}: {len(mine)} samples from {len(clips)} clips",
          flush=True)

    for ci, s in mine:
        clip_id, subset, _ = clips[ci]
        sample_id = f"{clip_id}_{s}"
        pair_idx = ci * args.sets_per_clip + s
        sdir = args.out / "samples" / sample_id
        lat_path = lat_dir / f"pair_{pair_idx:06d}.pt"
        # Resume support: skip samples that are already complete.
        if (sdir / "proxy.json").exists() and (not vae or lat_path.exists()):
            continue
        t0 = time.time()
        # Per-sample seed so results do not depend on task sharding.
        rng = np.random.default_rng([args.seed, ci, s])
        try:
            out = make_sample(clip_id, rng, args)
        except Exception:
            traceback.print_exc()
            out = None
        if out is None:
            print(f"skip {sample_id}", flush=True)
            continue
        rgb, proxy, record, render_args = out
        sdir.mkdir(exist_ok=True)
        mt.write_video(sdir / "rgb.mp4", rgb, args.fps)
        mt.write_video(sdir / "proxy.mp4", proxy, args.fps)
        (sdir / "proxy.json").write_text(json.dumps(record))
        if vae is not None:
            import torch
            proxy_lat = render_at(render_args, args.latent_res, args.latent_dot_radius,
                                  args.corner_code)
            mt.write_video(sdir / f"proxy.{args.latent_res}.mp4", proxy_lat, args.fps)
            torch.save({
                "z_source": encode(vae, rgb, args.latent_res),
                "z_proxy": encode(vae, proxy_lat, args.latent_res),
                "num_frames": record["num_frames"],
                "height": args.latent_res, "width": args.latent_res,
                "prompt_frame_id": record["start_frame"],
                "prompt_pixels": [q["pixel_xy"] for q in record["queries"]],
                "clip": clip_id, "sample_id": sample_id, "subset": subset,
                "layout": record["layout"], "num_queries": record["num_queries"],
                "latent_dot_radius": args.latent_dot_radius,
            }, lat_path)
        manifest.write("\t".join(map(str, [
            f"pair_{pair_idx:06d}", sample_id, clip_id, subset, record["layout"], record["num_queries"],
            record["start_frame"], f"{max(record['crowding']):.3f}"])) + "\n")
        manifest.flush()
        print(f"{sample_id} {subset} {record['layout']} q={record['num_queries']} "
              f"{time.time() - t0:.1f}s", flush=True)
    manifest.close()


if __name__ == "__main__":
    main()
