"""Build a portable code ZIP, optionally including the verified trained weights."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_utils import verify_entry
from pp_paths import MODELS, ROOT

EXCLUDED = {'.git', '__pycache__', '.pytest_cache', '.venv', '.venv-cpu', '.DS_Store'}


def main():
    """Collect repository code files (skipping caches, weights, data, outputs, symlinks), optionally add verified checkpoints, write the ZIP and test it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-checkpoints', action='store_true')
    parser.add_argument('--output', type=Path, required=True, help='New ZIP path outside the repository')
    args = parser.parse_args()
    output = args.output.resolve()
    if ROOT == output.parent or ROOT in output.parents:
        parser.error('Place the ZIP outside the code repository')
    if output.exists():
        parser.error(f'Output already exists: {output}')
    weights = []
    if args.with_checkpoints:
        manifest = json.loads((ROOT / 'configs/checkpoints.json').read_text())
        for entry in manifest['checkpoints']:
            path = Path(MODELS) / 'checkpoints' / entry['filename']
            print('Verifying', entry['filename'], flush=True)
            verify_entry(path, entry)
            weights.append((path, 'proxyposepro/models/checkpoints/' + entry['filename']))
    code = []
    for path in sorted(ROOT.rglob('*')):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(part in EXCLUDED for part in relative.parts):
            continue
        if path.suffix in {'.pyc', '.safetensors', '.zip'}:
            continue
        # Large asset directories are excluded; only their .gitkeep placeholders are kept.
        if relative.parts[0] in {'models', 'data', 'outputs'} and path.name != '.gitkeep':
            continue
        if path.is_symlink():
            continue
        code.append((path, 'proxyposepro/' + relative.as_posix()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, allowZip64=True) as archive:
        for path, name in code:
            archive.write(path, name)
        for path, name in weights:
            # Store large model tensors without recompression. Symlinks are dereferenced.
            archive.write(path, name, compress_type=ZIP_STORED)
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    print(f'Wrote {len(code)} code files and {len(weights)} checkpoints: {output}')
    print(f'Size: {output.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
