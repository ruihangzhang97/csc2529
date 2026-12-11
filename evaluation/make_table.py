"""Format evaluator metrics, ignoring prediction/config JSONs in the same directory."""
import argparse
import json
from pathlib import Path

# (column name, key in the 'mean' dict, unit): ATE/RPE-t in mm, ARE/RPE-r in degrees, 2D reprojection error in pixels.
FIELDS = [("ATE", "ate_mean_mm", "mm"), ("ARE", "are_mean_deg", "deg"),
          ("RPE-t", "rpe_trans_mean_mm", "mm"), ("RPE-r", "rpe_rot_mean_deg", "deg"),
          ("2D", "2d_mean_px", "px")]


def metric_rows(directory):
    """Collect (file stem, 'mean' metrics dict) from every evaluator JSON in `directory`.

    Files without a 'mean' dict containing all FIELDS keys (e.g. predictions or configs) are ignored.
    """
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("mean"), dict):
            if all(key in data["mean"] for _, key, _ in FIELDS):
                rows.append((path.stem, data["mean"]))
    return rows


def main():
    """CLI entry point: print a plain-text (or LaTeX with --latex) table of ATE, ARE, RPE-t, RPE-r and 2D error."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics_dir", required=True)
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()
    rows = metric_rows(args.metrics_dir)
    if not rows:
        ap.error(f"no evaluator metrics found in {args.metrics_dir}")
    sep = " & " if args.latex else "  "
    print(sep.join(["Method"] + [f"{name} ({unit})" for name, _, unit in FIELDS]))
    for name, mean in rows:
        values = [f"{mean[k]:.4g}" if mean[k] is not None else "-" for _, k, _ in FIELDS]
        print(sep.join([name] + values) + (r" \\" if args.latex else ""))


if __name__ == "__main__":
    main()
