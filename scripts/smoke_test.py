"""Exercise the real pose evaluator with synthetic data; not a paper benchmark."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from evaluation.evaluate_slam import run_one


def write_fixture(root, offset_m=0.0):
    """Nonzero window anchor catches accidental absolute-frame indexing."""
    root = Path(root)
    scene = root / 'benchmark' / 'synthetic_00001'
    (scene / 'meta').mkdir(parents=True, exist_ok=True)
    def save(path, value):
        """Write value as indented JSON to path."""
        path.write_text(json.dumps(value, indent=2))
    save(scene / 'scene_meta.json', dict(dataset='synthetic', scene_name=scene.name,
         K=[[100, 0, 32], [0, 100, 32], [0, 0, 1]], image_width=64, image_height=64,
         depth_scale_to_meters=0.001, n_frames=5, objects={'0': {}}))
    save(scene / 'prompt_meta.json', {'object_coordinates': [[0, 0, 0]]})
    rows = []
    for fid in range(5):
        pose = np.eye(4)
        pose[:3, 3] = [0.01 * fid, 0, 1]
        save(scene / 'meta' / f'{fid:04d}_meta.json',
             {'objects': {'0': {'R': pose[:3, :3].tolist(), 't': pose[:3, 3].tolist()}}})
        if fid >= 2:
            pose[0, 3] += offset_m
            rows.append(dict(scene_name=scene.name, obj_id=0, frame_idx=fid-2, pose_4x4=pose.tolist()))
    save(root / 'windows.json', dict(dataset='synthetic', window_size=3, stride=1,
         scenes=[dict(scene_id=1, top_windows=[dict(anchor_frame=2)])]))
    save(root / 'predictions.json', rows)
    return root / 'predictions.json', root / 'windows.json', root / 'benchmark'


def run(root):
    """For an exact and a 10 mm-shifted synthetic prediction set, run evaluate_slam.run_one and assert the mean metrics match the expected values."""
    for label, offset in [('exact', 0.0), ('shift_10mm', 0.01)]:
        directory = Path(root) / label
        predictions, windows, benchmark = write_fixture(directory, offset)
        output = directory / 'metrics.json'
        run_one(predictions, windows, benchmark, label, output)
        metrics = json.loads(output.read_text())['mean']
        expected = dict(ate_mean_mm=offset * 1000, are_mean_deg=0,
                        rpe_trans_mean_mm=0, rpe_rot_mean_deg=0, **{'2d_mean_px': offset * 100})
        for key, value in expected.items():
            if not np.isclose(metrics[key], value, atol=1e-5):
                raise AssertionError(f'{label}: {key} = {metrics[key]}, expected {value}')
        print(label, metrics)
    print('PASS: synthetic CPU evaluation. These numbers are not report results.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', help='New directory to retain synthetic fixtures and metrics')
    args = parser.parse_args()
    if args.output_dir:
        destination = Path(args.output_dir)
        destination.mkdir(parents=True, exist_ok=False)
        run(destination)
    else:
        with tempfile.TemporaryDirectory(prefix='proxypose-smoke-') as directory:
            run(directory)
