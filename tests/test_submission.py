"""CPU regression tests for metric correctness, errors, paths and launchers."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from evaluation.evaluate_slam import evaluate, gather_poses, run_one
from evaluation.make_table import metric_rows
from evaluation.slam_metrics import compute_slam_metrics
from pp_paths import expand
from scripts.smoke_test import write_fixture, run

ROOT = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    """Regression tests for metrics, error handling, path overrides and the shell launchers (CPU only)."""
    def test_end_to_end_known_errors(self):
        """The synthetic end-to-end run reproduces its known errors (0 for exact, 10 mm for the shifted track)."""
        with tempfile.TemporaryDirectory() as directory:
            run(directory)

    def test_rotation_error(self):
        """A constant known rotation produces the expected rotation error."""
        truth = [np.eye(4) for _ in range(3)]
        prediction = [p.copy() for p in truth]
        for p in prediction:
            p[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = compute_slam_metrics(prediction, truth)['summary']
        self.assertAlmostEqual(result['are_mean_deg'], 90)
        self.assertAlmostEqual(result['rpe_rot_mean_deg'], 0)

    def test_duplicate_predictions_rejected(self):
        """Duplicate predictions for the same frame raise an error."""
        with tempfile.TemporaryDirectory() as directory:
            predictions, windows, benchmark = write_fixture(directory)
            rows = json.loads(predictions.read_text())
            predictions.write_text(json.dumps(rows + [rows[0]]))
            with self.assertRaisesRegex(ValueError, 'Duplicate prediction'):
                gather_poses(predictions, windows, benchmark)

    def test_missing_scene_rejected(self):
        """A benchmark scene with no predictions raises an error."""
        with tempfile.TemporaryDirectory() as directory:
            predictions, windows, _ = write_fixture(directory)
            with self.assertRaises(FileNotFoundError):
                gather_poses(predictions, windows, Path(directory) / 'missing')

    def test_multiple_queries_are_averaged(self):
        """Rows with different query_idx are scored as separate tracks and averaged (0 mm and 10 mm -> 5 mm)."""
        with tempfile.TemporaryDirectory() as directory:
            predictions, windows, benchmark = write_fixture(directory)
            rows = json.loads(predictions.read_text())
            shifted = []
            for row in rows:
                pose = np.array(row['pose_4x4'])
                pose[0, 3] += 0.01
                shifted.append(dict(row, pose_4x4=pose.tolist(), query_idx=1))
            rows = [dict(row, query_idx=0) for row in rows] + shifted
            predictions.write_text(json.dumps(rows))
            result = evaluate(predictions, windows, benchmark)
            self.assertEqual(result['n_sequences'], 2)
            self.assertEqual(result['n_queries_per_object'], [2])
            self.assertAlmostEqual(result['mean']['ate_mean_mm'], 5.0, places=3)

    def test_empty_results_fail(self):
        """Evaluating with no results fails instead of reporting empty metrics."""
        with tempfile.TemporaryDirectory() as directory:
            predictions, windows, benchmark = write_fixture(directory)
            predictions.write_text('[]')
            with self.assertRaisesRegex(ValueError, 'No evaluable'):
                run_one(predictions, windows, benchmark, 'empty', None)

    def test_table_ignores_predictions(self):
        """The results table reads metric files only and ignores raw prediction files."""
        with tempfile.TemporaryDirectory() as directory:
            predictions, windows, benchmark = write_fixture(directory)
            result = evaluate(predictions, windows, benchmark)
            (Path(directory) / 'metrics.json').write_text(json.dumps(result))
            self.assertEqual([name for name, _ in metric_rows(directory)], ['metrics'])

    def test_path_overrides_and_prompts(self):
        """PP_* overrides relocate known path prefixes but leave text prompts unchanged."""
        with patch.dict(os.environ, {'PP_MODELS': '/tmp/custom-models', 'PP_OUT': '/tmp/custom-out'}):
            self.assertEqual(expand('models/Wan/model.pt'), '/tmp/custom-models/Wan/model.pt')
            self.assertEqual(expand('${PP_OUT}/run'), '/tmp/custom-out/run')
            self.assertEqual(json.loads(expand('["models/a", "models/b"]')),
                             ['/tmp/custom-models/a', '/tmp/custom-models/b'])
            self.assertEqual(expand('A video of models moving'), 'A video of models moving')

    def test_launchers_help_without_gpu_from_other_directory(self):
        """Shell launchers print --help without GPU libraries, even when run from another directory."""
        for path in (ROOT / 'scripts').glob('*.sh'):
            if path.name == 'common.sh':
                continue
            with self.subTest(script=path.name):
                result = subprocess.run(['bash', str(path), '--help'], cwd='/tmp', capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('Usage:', result.stdout)

    def test_stage_one_allows_no_initial_checkpoint(self):
        """Teacher stage 1 starts without an initial checkpoint."""
        env = dict(os.environ, PYTHON='/usr/bin/true')
        result = subprocess.run(['bash', str(ROOT / 'scripts/train_teacher.sh'), '1'],
                                env=env, cwd='/tmp', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_model_fails_before_loading_gpu(self):
        """An invalid model/checkpoint argument fails early, before any GPU library is loaded."""
        result = subprocess.run(['bash', str(ROOT / 'scripts/eval_benchmark.sh'),
                                 'invalid', 'missing', 'ho3d', 'missing', 'output'],
                                cwd='/tmp', capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Model must be', result.stderr)


if __name__ == '__main__':
    unittest.main()
