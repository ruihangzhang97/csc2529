"""Verify installed checkpoint headers and SHA-256 hashes without loading tensors."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_utils import verify_entry
from pp_paths import MODELS, ROOT


def main():
    """Verify each manifest checkpoint under --directory, print PASS/FAIL per file; returns 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path(MODELS) / 'checkpoints')
    args = parser.parse_args()
    entries = json.loads((ROOT / 'configs/checkpoints.json').read_text())['checkpoints']
    failures = []
    for entry in entries:
        try:
            info = verify_entry(args.directory / entry['filename'], entry)
            print(f'PASS: {entry["filename"]} ({info["kind"]}, {info["tensor_count"]} tensors)')
        except (OSError, ValueError, KeyError) as exc:
            failures.append(str(exc))
            print(f'FAIL: {exc}')
    if failures:
        return 1
    print('All supplied checkpoint bytes match the manifest. GPU execution is a separate check.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
