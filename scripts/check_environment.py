"""Check prerequisites without starting inference, training, or downloads."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pp_paths import expand
from checkpoint_utils import inspect_checkpoint


def main():
    """Parse flags, check packages / GPU / checkpoint / config paths, print PASS or FAIL lines; returns the process exit code (1 on any problem)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='Also check GPU runtime packages, CUDA and FFmpeg')
    parser.add_argument('--config', type=Path, help='Check model/data paths in a selected YAML config')
    parser.add_argument('--checkpoint', type=Path, help='Check a trained checkpoint supplied separately')
    parser.add_argument('--checkpoint-kind', choices=['full', 'lora'],
                        help='Detect full-model/adapter mixups before loading GPU models')
    args = parser.parse_args()
    problems = []
    packages = ['numpy']
    if args.gpu:
        packages += ['torch', 'torchvision', 'accelerate', 'transformers', 'peft',
                     'safetensors', 'yaml', 'scipy', 'cv2', 'imageio', 'trimesh']
    # Presence check only (find_spec); nothing is imported here except torch for the GPU check.
    for package in packages:
        if importlib.util.find_spec(package) is None:
            problems.append(f'Missing Python package: {package}')
    if args.gpu:
        if not shutil.which('ffmpeg'):
            problems.append('FFmpeg is missing from PATH')
        if importlib.util.find_spec('torch'):
            try:
                import torch
                if not torch.cuda.is_available():
                    problems.append('CUDA GPU is unavailable in this Python environment')
                else:
                    print('GPU:', torch.cuda.get_device_name(0))
            except Exception as exc:
                problems.append(f'PyTorch import failed: {exc}')
    if args.checkpoint:
        try:
            info = inspect_checkpoint(args.checkpoint, args.checkpoint_kind)
            print('Checkpoint:', info['kind'], info['tensor_count'], 'tensors')
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f'Checkpoint check failed: {exc}')
    if args.config:
        try:
            import yaml
            config = expand(yaml.safe_load(args.config.read_text()))
            keys = ['model_paths', 'tokenizer_path', 'wan_root', 'teacher_lora',
                    'student_lora', 'student_init', 'latent_cache_dir']
            for key in keys:
                value = config.get(key)
                if not value:
                    continue
                # model_paths is stored as a JSON-encoded string of (possibly nested) path lists.
                paths = json.loads(value) if key == 'model_paths' and isinstance(value, str) else value
                def flatten(value):
                    """Recursively yield the string leaves of a (possibly nested) list of paths."""
                    if isinstance(value, list):
                        for child in value:
                            yield from flatten(child)
                    else:
                        yield value
                for item in flatten(paths):
                    if not Path(item).exists():
                        problems.append(f'{key}: missing {item}')
        except Exception as exc:
            problems.append(f'Cannot inspect config: {exc}')
    print('Python:', sys.executable)
    if problems:
        print('\n'.join('FAIL: ' + problem for problem in problems))
        print('See README.md for setup and docs/REPRODUCIBILITY.md for missing project assets.')
        return 1
    print('PASS: requested prerequisites found. This is not a model execution test.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
