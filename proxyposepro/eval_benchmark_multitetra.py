#!/usr/bin/env python3
"""Benchmark evaluation: single-object 6-DoF tracking from several independent queries (default 4) per benchmark sequence.

For each scene in the given window files and for each of the N query pixels (see "Query points" below), takes the object's ground-truth pose at the
first frame and the query pixel, makes a square crop around that pixel, generates the proxy video for the window (chaining 29-frame clips when more frames are requested), tracks the tetrahedron,
and converts the tetra's relative motion into object poses: tetra depth is rescaled to the measured depth at the prompt pixel and the first-frame GT
object pose is carried along rigidly. Writes a JSON list of per-frame 4x4 poses per benchmark; every row carries its `query_idx`, so the scorer
(evaluation/evaluate_slam.py) can average over the queries of a sequence and then over sequences.

Query points (priority order):
  1. --query_points "u,v;u,v;u,v;u,v" (alias --input): explicit full-image pixel coordinates, used for every scene.
  2. the first --num_queries entries of `pixel_coordinates` in each scene's prompt_meta.json (the benchmark's own prompts).
  3. PLACEHOLDER_QUERY_FRACTIONS, used only to fill up to --num_queries when a scene has fewer prompts. These are stand-in points
     (a 2x2 grid around the image centre) and are NOT the report's query points; replace them before quoting numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image

import _setup_path
import infer_multitetra as im
from infer_multitetra import fit
from train_partial_noise import load_config

RES = im.RES


def configure_resolution(res):
    """Set the working resolution in this module, infer_multitetra and fit_tetra_poses (blob size, tetra half-size, mean-shift radius)."""
    global RES
    RES = res
    im.RES = res
    im.HALF_PX = 15.5 * res / 256
    im.BLOB_SIGMA_PX = 0.012 * res
    fit.RES = res
    fit.mean_shift.__defaults__ = (5.0 * res / 256, 6)
# Flip y and z: converts between the tracker's camera frame (y up, looking down -z) and OpenCV's (y down, z forward).
S = np.diag([1.0, -1.0, -1.0])


# PLACEHOLDER query points as fractions (x, y) of image width/height. Stand-ins until the report's exact query points are supplied:
# they may fall off the object, so results from placeholder queries (query_source == "placeholder") are not meaningful accuracy numbers.
PLACEHOLDER_QUERY_FRACTIONS = [(0.4, 0.4), (0.6, 0.4), (0.4, 0.6), (0.6, 0.6)]


def parse_query_points(text):
    """Parse "u,v;u,v;..." into a list of (u, v) float pixel pairs; raise SystemExit with a clear message on malformed input."""
    try:
        pts = [tuple(float(c) for c in item.split(",")) for item in text.split(";") if item.strip()]
        assert pts and all(len(p) == 2 for p in pts)
    except (ValueError, AssertionError):
        raise SystemExit(f'--query_points must look like "u,v;u,v;u,v;u,v", got {text!r}')
    return pts


def build_queries(sc, num_queries, override=None):
    """Return `num_queries` query dicts for one scene: {pixel (u, v) ints, depth (m), object_coordinate (3,), source}.

    Source is 'cli' (explicit --query_points), 'prompt_meta' (benchmark prompts) or 'placeholder' (fill-in). Depth is read at the pixel (falling back
    to the GT object depth if invalid); the object-frame coordinate is back-projected from pixel+depth and mapped through the inverse GT pose at the
    window's first frame (prompt_meta supplies its own object coordinate)."""
    h, w = sc["depth0"].shape
    if override is not None:
        cand = [(p, "cli", None) for p in override]
    else:
        cand = [(tuple(px), "prompt_meta", oc) for px, oc in zip(sc["prompts"], sc["prompt_objcoords"])]
        for fx, fy in PLACEHOLDER_QUERY_FRACTIONS:
            if len(cand) >= num_queries:
                break
            cand.append(((fx * w, fy * h), "placeholder", None))
    queries = []
    R0, t0 = sc["T_gt0"][:3, :3], sc["T_gt0"][:3, 3]
    for (u, v), source, objcoord in cand[:num_queries]:
        u, v = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
        d = float(sc["depth0"][v, u])
        if not np.isfinite(d) or d <= 0:
            d = float(t0[2])
        if objcoord is None:
            p_cam = d * (np.linalg.inv(sc["K"]) @ np.array([u, v, 1.0]))
            objcoord = R0.T @ (p_cam - t0)
        queries.append({"pixel": (u, v), "depth": d, "object_coordinate": [float(x) for x in objcoord], "source": source})
    return queries


def get_square_crop_prompt(prompt_pixel, resolution):
    """Square crop box (x1, y1, x2, y2) of side min(h, w) centred on the prompt pixel, clamped to stay inside the image."""
    h, w = resolution
    u, v = prompt_pixel
    side = min(h, w)
    x1 = int(np.clip(u - side // 2, 0, w - side))
    y1 = int(np.clip(v - side // 2, 0, h - side))
    return x1, y1, x1 + side, y1 + side


def adjust_intrinsics_crop(K, crop_box, res):
    """Update camera intrinsics K for cropping to `crop_box` and resizing to res x res (shift principal point, then scale focal lengths and principal point)."""
    x1, y1, x2, y2 = crop_box
    K = K.copy()
    K[0, 2] -= x1
    K[1, 2] -= y1
    sx, sy = res / (x2 - x1), res / (y2 - y1)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] *= sx
    K[1, 2] *= sy
    return K


def set_camera(K):
    """Install the (cropped, resized) intrinsics into the pose-fitting module: mean focal length and principal point (+0.5 for pixel-centre convention)."""
    fit.F_PX = 0.5 * (K[0, 0] + K[1, 1])
    fit.CX = K[0, 2] + 0.5
    fit.CY = K[1, 2] + 0.5


def convert_tracking_results(input_depth, input_transform, T_camera_proxys):
    """Turn tracked tetra poses (camera -> tetra, OpenCV convention, arbitrary scale) into object poses: rescale translations so frame 0 is at the measured depth,
    then right-multiply by the fixed tetra-to-object transform inv(T0) @ GT0 so the object moves rigidly with the tetra."""
    T = T_camera_proxys.copy()
    # Monocular scale is arbitrary: rescale translations so the first-frame depth equals the measured prompt-pixel depth.
    T[:, :3, 3] *= input_depth / T[0, 2, 3]
    # Fixed transform from the tetra frame at frame 0 to the object frame (so the object is assumed rigidly attached to the tetra).
    T_proxy_object = np.linalg.inv(T[0]) @ input_transform
    return T @ T_proxy_object[None]


def load_scene(seq, num_frames, extra=0, stride=1):
    """Load one benchmark sequence: window start/end, reference object, scene intrinsics K, all prompt pixels (+ object coordinates), the first-frame depth map in
    metres, the object's GT pose at the first frame, and the colour frames (padded by repeating the last frame if the video is shorter than requested)."""
    frame_meta = json.loads((seq / "frame_meta.json").read_text())
    win = frame_meta["top_windows"][0]
    start, end = win["anchor_frame"], win["end_frame"]
    oid = frame_meta["reference_obj_id"]
    scene_meta = json.loads((seq / "scene_meta.json").read_text())
    prompt_meta = json.loads((seq / "prompt_meta.json").read_text())
    prompts = [tuple(p) for p in prompt_meta["pixel_coordinates"]]
    prompt_objcoords = prompt_meta.get("object_coordinates") or [None] * len(prompts)
    depth = np.asarray(Image.open(sorted((seq / "depth").glob("*.png"))[start])).astype(np.float32)
    depth *= scene_meta["depth_scale_to_meters"]
    meta = json.loads(sorted((seq / "meta").glob("*.json"))[start].read_text())["objects"][str(oid)]
    T_gt0 = np.eye(4)
    T_gt0[:3, :3] = np.array(meta["R"])
    T_gt0[:3, 3] = np.array(meta["t"])
    color = sorted((seq / "color").glob("*.*"))[start:start + (num_frames + extra - 1) * stride + 1:stride]
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in color]
    frames += [frames[-1]] * (num_frames + extra - len(frames))
    return {"frame_meta": frame_meta, "scene_meta": scene_meta, "oid": oid, "prompts": prompts,
            "prompt_objcoords": prompt_objcoords, "depth0": depth, "T_gt0": T_gt0, "frames": frames,
            "K": np.array(scene_meta["K"], dtype=np.float64)}


def to_cv(R_bl, t_bl):
    """Convert tracker poses (y up, camera looks down -z) to OpenCV camera convention (y down, z forward) as 4x4 matrices, using the flip S = diag(1, -1, -1)."""
    T = np.tile(np.eye(4), (len(R_bl), 1, 1))
    T[:, :3, :3] = S[None] @ R_bl
    T[:, :3, 3] = (S[None] @ t_bl[..., None])[..., 0]
    return T


def generate_and_track(pipe, context, cfg, src, q, seed, steps):
    """One clip: assign a hue to the query, render and encode the first proxy frame, generate the proxy video for the source frames, decode and track. Returns (4x4 poses, track dict, generated frames, latents, hues)."""
    hues = im.assign_hues(q, seed)
    zs = im.encode(pipe, src)
    z_f1 = im.encode(pipe, im.render_first_frame(q, hues)[None])
    z_gen = im.sample(pipe, context, zs, z_f1, zs.shape[2], cfg.num_partial_frames, cfg.noise_offset, steps, seed)
    gen = im.decode(pipe, z_gen)
    tr = im.track(gen, q, hues)[0]
    return to_cv(np.array(tr["R"]), np.array(tr["t"])), tr, gen, z_gen, hues


def track_window(pipe, context, cfg, src, q, total, clip, mode, seed, steps):
    """Track one query over `total` frames. mode 'direct' (or total <= clip) generates all at once; 'chain' runs consecutive clips overlapping by one frame, restarting each clip
    at the previous clip's last pose (re-projected to pixels), rescaling its depth to match and composing the relative motion onto the accumulated pose."""
    if mode == "direct" or total <= clip:
        T, tr, gen, z, hues = generate_and_track(pipe, context, cfg, src[:total], q, seed, steps)
        return T, [(tr, src[:total], gen, z, q, hues)]
    T_all = np.zeros((total, 4, 4))
    clips, a = [], 0
    while True:
        # Clip 0 starts at the given query; later clips start at the last pose of the previous clip, projected back to pixels.
        if a == 0:
            qa = q
        else:
            qa = fit.project(S @ T_all[a, :3, 3])[None]
        T, tr, gen, z, hues = generate_and_track(pipe, context, cfg, src[a:a + clip], qa, seed, steps)
        clips.append((tr, src[a:a + clip], gen, z, qa, hues))
        n = min(clip, total - a)
        if a == 0:
            T_all[:n] = T[:n]
        else:
            T = T.copy()
            # Match this clip's depth scale to the accumulated pose at its first frame.
            T[:, :3, 3] *= T_all[a, 2, 3] / T[0, 2, 3]
            # Motion relative to this clip's first frame, applied to the accumulated pose at the same frame.
            M = T @ np.linalg.inv(T[0])[None]
            T_all[a:a + n] = M[:n] @ T_all[a][None]
        if a + n >= total:
            return T_all, clips
        # Next clip starts on this clip's last frame (one-frame overlap).
        a += clip - 1


def main():
    """CLI driver: load the model once, then for every (seed, stride, filter file) not yet written, run all scenes and write the pose results JSON."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--benchmark_path", required=True)
    ap.add_argument("--filter_json", required=True, nargs="+",
                    help="benchmark window file(s); only their scenes are run (one model load for all)")
    ap.add_argument("--out_json", required=True, nargs="+", help="one results file per --filter_json; existing ones are skipped")
    ap.add_argument("--vis_dir", default=None, help="optional, single benchmark: per-scene visualization.mp4 here")
    ap.add_argument("--vis", action="store_true", help="per-scene visualizations next to each out_json (<out>_vis/)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--tracker", default=None, choices=["v1", "v2", "v3"],
                    help="analysis/fit_tetra_poses.py TRACKER (default: its own default, v3)")
    ap.add_argument("--seed", type=int, nargs="+", default=[0],
                    help="one or more seeds, all with one model load; with several, --out_json must contain {seed}")
    ap.add_argument("--res", type=int, default=256, help="generation resolution (the model was trained at 256)")
    ap.add_argument("--frames", type=int, default=None, help="frames of each window to predict (default: one clip, 29)")
    ap.add_argument("--stride", type=int, nargs="+", default=[1],
                    help="take every stride-th window frame (2 for models trained on every 2nd frame); poses are "
                         "written at window offsets 0, stride, 2 stride, ... so scoring compares the matching GT frames; several: --out_json must contain {stride}")
    ap.add_argument("--num_queries", type=int, default=4,
                    help="independent queries tracked per sequence (default 4, as in the report); each is scored separately and averaged")
    ap.add_argument("--query_points", "--input", dest="query_points", default=None, metavar='"u,v;u,v;u,v;u,v"',
                    help="explicit full-image pixel query points used for every scene (overrides prompt_meta.json); "
                         "if omitted, prompt_meta.json points are used and any shortfall is filled with PLACEHOLDER points")
    ap.add_argument("--mode", choices=["chain", "direct"], default="chain",
                    help="--frames beyond one clip: chain 29-frame clips, or generate all frames at once")
    args = ap.parse_args()
    override = parse_query_points(args.query_points) if args.query_points else None
    if override is not None:
        args.num_queries = len(override)
    if args.num_queries < 1:
        raise SystemExit("--num_queries must be at least 1")
    if args.tracker:
        fit.TRACKER = args.tracker
    configure_resolution(args.res)

    cfg = load_config(["--config", args.config])
    num_frames = 4 * (cfg.max_latent_frames - 1) + 1
    if len(args.filter_json) != len(args.out_json):
        raise SystemExit("--filter_json and --out_json need the same number of entries")
    if len(args.seed) > 1 and not all("{seed}" in o for o in args.out_json) or \
            len(args.stride) > 1 and not all("{stride}" in o for o in args.out_json):
        raise SystemExit("several --seed/--stride values need {seed}/{stride} in every --out_json")
    # Cartesian product of seeds, strides and filter files; finished outputs are skipped.
    runs = [(Path(f), Path(o.format(seed=sd, stride=st)), sd, st)
            for sd in args.seed for st in args.stride for f, o in zip(args.filter_json, args.out_json)]
    todo = [r for r in runs if not r[1].exists()]
    for f, o, _, _ in runs:
        if o.exists():
            print(f"skip {f}: {o} exists")
    if not todo:
        return
    t_load = time.time()
    pipe, context = im.build_pipeline(cfg, args.lora)
    print(f"model loaded in {time.time() - t_load:.0f} s", flush=True)

    for filter_json, out, seed, stride in todo:
        if out.exists():
            print(f"skip {filter_json}: {out} exists")
            continue
        filt = json.loads(filter_json.read_text())
        scenes = [Path(args.benchmark_path) / f"{filt['dataset']}_{s['scene_id']:05d}" for s in filt["scenes"]]
        vis_dir = Path(args.vis_dir) if args.vis_dir else (out.parent / f"{out.stem}_vis" if args.vis else None)
        print(f"=== {filt['dataset']}: {len(scenes)} scenes at {RES} px, seed {seed}, stride {stride} -> {out}", flush=True)
        results = []
        for seq in scenes:
            total = args.frames or num_frames
            sc = load_scene(seq, total, extra=(num_frames if args.mode == "chain" and total > num_frames else 0),
                            stride=stride)
            h, w = sc["frames"][0].shape[:2]
            queries = build_queries(sc, args.num_queries, override)
            if any(qd["source"] == "placeholder" for qd in queries):
                print(f"{seq.name}: WARNING using PLACEHOLDER query points for some of the {len(queries)} queries", flush=True)
            obj_meta = sc["scene_meta"]["objects"][str(sc["oid"])]
            for qi, qd in enumerate(queries):
                box = get_square_crop_prompt(qd["pixel"], (h, w))
                x1, y1, x2, y2 = box
                # Square crop around this query pixel, resized to the model resolution.
                src = np.stack([np.asarray(Image.fromarray(f[y1:y2, x1:x2]).resize((RES, RES), Image.BILINEAR))
                                for f in sc["frames"]])
                set_camera(adjust_intrinsics_crop(sc["K"], box, RES))
                s = RES / (x2 - x1)
                # Query pixel in cropped/resized coordinates.
                q = np.array([[(qd["pixel"][0] - x1) * s, (qd["pixel"][1] - y1) * s]])
                t_gen = time.time()
                T_cp, clips = track_window(pipe, context, cfg, src, q, total, num_frames, args.mode, seed, args.steps)
                t_gen = time.time() - t_gen
                poses = convert_tracking_results(qd["depth"], sc["T_gt0"], T_cp)
                for f, T in enumerate(poses):
                    results.append({"scene_name": sc["scene_meta"]["scene_name"], "dataset": sc["scene_meta"]["dataset"],
                                    "obj_id": sc["oid"], "object_class": obj_meta.get("class_name"), "frame_idx": f * stride,
                                    "query_idx": qi, "query_pixel": list(qd["pixel"]), "query_source": qd["source"],
                                    "object_coordinate": qd["object_coordinate"],
                                    "pose_4x4": T.tolist(), "time_sec": 0.0})
                # Total rotation (degrees) between first and last tracked pose, printed as a quick sanity statistic.
                rot = np.degrees(np.arccos(np.clip((np.trace(T_cp[-1, :3, :3] @ T_cp[0, :3, :3].T) - 1) / 2, -1, 1)))
                print(f"{seq.name} query {qi + 1}/{len(queries)} [{qd['source']}] at {qd['pixel']}: {len(poses)} frames in {len(clips)} clip(s), tracked "
                      f"{'+'.join(str(sum(c[0]['ok'])) for c in clips)}, rotation by last frame {rot:.1f} deg, "
                      f"{t_gen:.1f} s generate+track ({t_gen / sum(len(c[1]) for c in clips):.2f} s/frame)", flush=True)
                if vis_dir:
                    for k, (tr, csrc, gen, z, cq, hues) in enumerate(clips):
                        im.save(vis_dir, seq.name + f"_q{qi}" + (f"_clip{k}" if len(clips) > 1 else ""), csrc, gen, None, z, cq, hues, 8)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results))
        print(f"wrote {len(results)} poses ({args.num_queries} queries) for {len(scenes)} scenes -> {out}", flush=True)


if __name__ == "__main__":
    main()
