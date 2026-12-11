#!/usr/bin/env python3
"""Summarize VAE round-trip results as a markdown table.

Reads every *.json written by vae_roundtrip_test.py in a result directory and prints one row per config (resolution, dot radius, palette size, corner code, then the summary metrics), sorted by resolution (descending), radius, palette, corners. NaN metrics are shown as "-".

Usage: python summarize_vae_roundtrip.py RESULT_DIR
"""
import argparse
import json
from pathlib import Path

COLS = [("recall", "{:.3f}"), ("det_recall", "{:.3f}"), ("color_acc", "{:.3f}"),
        ("loc_err", "{:.2f}"), ("delta_e", "{:.1f}"), ("marked_acc", "{:.3f}"),
        ("bg_leak", "{:.4f}"), ("psnr", "{:.1f}"), ("mean_num_queries", "{:.1f}")]


def main():
    """Parse the result directory, load and sort the per-config JSONs, and print the markdown table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result_dir", type=Path)
    args = ap.parse_args()
    rows = []
    for f in sorted(args.result_dir.glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        rows.append((c["resolution"], c["dot_radius"], c["num_queries"], c["corner_code"],
                     r["summary"]))
    rows.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    head = ["res", "radius", "palette", "corners"] + [k for k, _ in COLS]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for res, rad, k, code, s in rows:
        vals = [fmt.format(s[key]) if s.get(key) == s.get(key) else "-" for key, fmt in COLS]
        print("| " + " | ".join([str(res), f"{rad:g}", str(k), code] + vals) + " |")


if __name__ == "__main__":
    main()
