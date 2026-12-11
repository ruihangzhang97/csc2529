"""Verify and install the three supplied checkpoints. No network or GPU required."""
import argparse
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_utils import verify_entry
from pp_paths import MODELS, ROOT


def install(source, destination, manifest, link=False):
    """Verify every manifest checkpoint in source (and any existing destination file), then copy or symlink missing ones into destination."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    # Verify every input and destination before making changes.
    for entry in manifest['checkpoints']:
        path = source / entry['filename']
        print('Verifying', path.name, flush=True)
        verify_entry(path, entry)
        target = destination / entry['filename']
        if target.exists() or target.is_symlink():
            if target.resolve() != path:
                verify_entry(target, entry)
    # Only reached after all verification has passed, so a failure leaves the destination untouched.
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest['checkpoints']:
        path, target = source / entry['filename'], destination / entry['filename']
        if target.exists() or target.is_symlink():
            print('Already installed:', target.name)
        elif link:
            target.symlink_to(path)
            print('Linked:', target.name)
        else:
            shutil.copy2(path, target)
            print('Copied:', target.name)


def main():
    """Parse arguments, load configs/checkpoints.json and install; exits with status 1 and a message on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the supplied .safetensors files')
    parser.add_argument('--destination', type=Path, default=Path(MODELS) / 'checkpoints')
    parser.add_argument('--link', action='store_true', help='Use local symlinks instead of copying; keep the source directory')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'configs/checkpoints.json').read_text())
    try:
        install(args.source, args.destination, manifest, args.link)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Checkpoint installation failed: {exc}\n')


if __name__ == '__main__':
    main()
