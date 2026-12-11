"""Score object-pose predictions in the documented uniform format, averaging over queries.

frame_idx is an offset from the selected window anchor, not an absolute frame.
Each prediction row may carry a `query_idx` (default 0) and, optionally, the query's
`object_coordinate`; every (scene, object, query) track is scored as its own sequence and
all sequences are averaged equally, i.e. the mean over the queries of a video and then
over videos when every video has the same number of queries (the report uses four).
See docs/REPRODUCIBILITY.md.
"""
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

from evaluation.dataset import UniformDataset
from evaluation.slam_metrics import compute_slam_metrics


def load_json(path):
    """Read and parse a JSON file."""
    with open(path) as f:
        return json.load(f)


def build_anchor_lookup(filter_json):
    """Map scene name ('<dataset>_<id:05d>') to the anchor frame of its top-ranked window.

    Returns (lookup, parsed filter json).
    """
    filt = load_json(filter_json)
    lookup = {}
    for s in filt["scenes"]:
        name = f"{filt['dataset']}_{s['scene_id']:05d}"
        lookup[name] = s["top_windows"][0]["anchor_frame"]
    return lookup, filt


def gather_poses(results_json, filter_json, uniform_root):
    """Group predicted and GT poses by (scene, object) from the predictions JSON.

    Validates window-relative frame_idx, requires stride 1, rejects duplicates and non-finite
    or non-4x4 poses. Returns (model, dataset, groups, dataset cache) where groups[(scene, oid, query_idx)]
    holds {'pred': {frame_idx: pose}, 'gt': {frame_idx: pose}, 'objcoord': query object-space point or None}.
    """
    data = load_json(results_json)
    anchor_lookup, filt = build_anchor_lookup(filter_json)
    n_frames = filt["window_size"]
    stride = filt.get("stride", 1)
    if stride != 1:
        raise ValueError("This scorer expects stride=1 windows and raw window-relative frame offsets")

    ds_cache = {}
    groups = defaultdict(lambda: {"pred": {}, "gt": {}, "objcoord": None})

    if "predictions" not in data:
        data = {"predictions": data}

    for p in data["predictions"]:
        scene = p["scene_name"]
        oid = p.get("obj_id", p.get("object_id"))
        fid = p["frame_idx"]
        if scene not in anchor_lookup:
            raise ValueError(f"Scene {scene!r} is absent from the selected window file")
        if not isinstance(fid, int) or not 0 <= fid < n_frames:
            raise ValueError(f"Invalid window-relative frame_idx: {fid}")
        anchor = anchor_lookup[scene]

        if not filt["dataset"] in scene:
            continue

        cache_key = (scene, oid, anchor)
        if cache_key not in ds_cache:
            scene_dir = Path(uniform_root) / scene
            if not scene_dir.exists():
                raise FileNotFoundError(f"Missing benchmark scene: {scene_dir}")
            try:
                ds = UniformDataset(str(scene_dir), oid, anchor, n_frames, stride)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid scene {scene}: {exc}") from exc
            ds_cache[cache_key] = ds
        ds = ds_cache[cache_key]

        qi = p.get("query_idx", 0)
        key = (scene, oid, qi)
        if fid in groups[key]["pred"]:
            raise ValueError(f"Duplicate prediction for {scene}, object {oid}, query {qi}, frame {fid}; give each query its own query_idx")
        if p.get("object_coordinate") is not None:
            groups[key]["objcoord"] = np.asarray(p["object_coordinate"], dtype=float)
        pose = np.asarray(p["pose_4x4"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Non-finite or non-4x4 pose for {scene}, frame {fid}")
        groups[key]["pred"][fid] = pose
        groups[key]["gt"][fid] = ds.get_gt_pose(fid)

    return (
        data.get("model", "unknown"),
        data.get("dataset", "unknown"),
        groups,
        ds_cache,
    )


def evaluate(results_json, filter_json, uniform_root):
    """Compute trajectory metrics per (scene, object, query) track and average them over all tracks.

    Sequences with fewer than 3 predicted frames are skipped. Returns None if nothing is evaluable.
    """
    model, dataset, groups, ds_cache = gather_poses(
        results_json, filter_json, uniform_root
    )

    all_summaries = []
    per_scene = {}

    queries_per_object = defaultdict(int)
    for scene, oid, _ in groups:
        queries_per_object[(scene, oid)] += 1

    for (scene, oid, qi), poses in sorted(groups.items()):
        fids = sorted(poses["pred"].keys())
        if len(fids) < 3:
            continue

        pred_list = [poses["pred"][f] for f in fids]
        gt_list = [poses["gt"][f] for f in fids]

        p0 = None
        matching_key = [k for k in ds_cache if k[0] == scene and k[1] == oid]

        # Proxy point p0 (object frame) of this query: the object coordinate stored with the predictions, else entry `qi`
        # of prompt_meta.json, otherwise the mesh vertex centroid, otherwise None (use the pose origin).
        proxy_pts_path = Path(uniform_root) / scene / "prompt_meta.json"
        if poses["objcoord"] is not None:
            p0 = poses["objcoord"]
        elif proxy_pts_path.exists() and qi < len(load_json(str(proxy_pts_path))["object_coordinates"]):
            p0 = np.array(load_json(str(proxy_pts_path))["object_coordinates"][qi])
        elif matching_key and ds_cache[matching_key[0]].has_mesh():
            p0 = np.array(ds_cache[matching_key[0]].get_gt_mesh().vertices).mean(axis=0)

        K = ds_cache[matching_key[0]].K if matching_key else None
        result = compute_slam_metrics(pred_list, gt_list, p0=p0, K=K)

        all_summaries.append(result["summary"])
        label = f"{scene}_obj{oid}" + (f"_q{qi}" if queries_per_object[(scene, oid)] > 1 else "")
        per_scene[label] = result["summary"]

    # Success rate: a track (one query of one video) succeeds if its mean ATE is below 10 / 20 / 50 mm.
    thresholds_mm = [10, 20, 50]
    success = {t: 0 for t in thresholds_mm}
    for s in all_summaries:
        for t in thresholds_mm:
            if s["ate_mean_mm"] < t:
                success[t] += 1

    n_total = len(all_summaries)
    if n_total == 0:
        return None

    success_rates = {}
    for t in thresholds_mm:
        success_rates[f"success_{t}mm"] = f"{success[t]}/{n_total}"
        success_rates[f"success_{t}mm_pct"] = round(success[t] / n_total * 100, 1)

    avg = {}
    # Mean of each summary metric over sequences (None entries, e.g. missing 2D, are ignored).
    for k in all_summaries[0]:
        values = [s[k] for s in all_summaries if s[k] is not None]
        avg[k] = round(float(np.mean(values)), 4) if values else None

    return {
        "model": model,
        "dataset": dataset,
        "n_sequences": len(all_summaries),
        "n_queries_per_object": sorted(set(queries_per_object.values())),
        "mean": avg,
        "success": success_rates,
        "per_scene": per_scene,
    }


def run_one(results_json, filter_json, uniform_root, label, output):
    """Evaluate one predictions file, optionally write the result JSON to `output`, and print a summary line."""
    if not Path(results_json).exists():
        raise FileNotFoundError(f"Predictions not found: {results_json}")

    result = evaluate(results_json, filter_json, uniform_root)
    if result is None:
        raise ValueError("No evaluable sequences with at least three frames")

    result["model"] = label

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(result, f, indent=2)

    print(f"{label}: {result['n_sequences']} seqs")


def main():
    """CLI entry point: parse arguments and run the trajectory evaluation."""
    ap = argparse.ArgumentParser(
        description="Trajectory metrics (ATE, ARE, RPE, drift, 2D error) reported in the paper."
    )
    ap.add_argument("--results_json", required=True, help="Predictions JSON (list of per-frame poses)")
    ap.add_argument("--filter_json", required=True, help="Benchmark window file, e.g. evaluation/benchmarks/ho3d/w1_f49.json")
    ap.add_argument("--uniform_root", required=True, help="Root of the benchmark in uniform format")
    ap.add_argument("--output", default=None, help="Where to write the metrics JSON")
    ap.add_argument("--label", default="method", help="Method name stored in the output")
    args = ap.parse_args()

    run_one(args.results_json, args.filter_json, args.uniform_root, args.label, args.output)


if __name__ == "__main__":
    main()
