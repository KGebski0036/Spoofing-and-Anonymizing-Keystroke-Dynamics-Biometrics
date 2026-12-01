import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SweepEvaluationTests(unittest.TestCase):
    def test_offline_runner_preserves_existing_results(self):
        runner = load_module('offline_output_test', 'experiments/run_large_scale_offline_eval.py')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            existing = output / 'offline_trials.csv'
            existing.write_text('existing data', encoding='utf-8')
            with patch.object(sys, 'argv', ['offline', '--models', 'model.keras', '--out-dir', str(output)]), \
                 patch.object(runner, 'sample_unseen_users') as sample:
                with self.assertRaises(SystemExit) as error:
                    runner.main()
                self.assertEqual(error.exception.code, 2)
                sample.assert_not_called()
            self.assertEqual(existing.read_text(encoding='utf-8'), 'existing data')

    def test_full_grid_and_new_ids(self):
        sweep = load_module('sweep_grid_test', 'experiments/run_model_sweep.py')
        expected_grid = {
            'MAX_SECTION_LEN': [60, 80, 100],
            'MIN_SECTION_KEYSTROKES': [10],
            'TRAIN_USERS': [30000],
            'EVAL_USERS': [400],
            'EPOCHS': [40],
            'EMBEDDING_DIM': [64, 128, 256],
            'COSINE_SCALE': [15.0],
            'COSINE_MARGIN': [0.1],
        }
        self.assertEqual(sweep.PARAM_GRID, expected_grid)
        configs = sweep.build_combinations(sweep.PARAM_GRID)
        self.assertEqual(len(configs), 9)
        self.assertEqual(len({sweep.hash_config(c) for c in configs}), 9)
        for config in configs:
            old_config = {k: v for k, v in config.items() if k != 'EVAL_USERS'}
            self.assertNotEqual(sweep.hash_config(config), sweep.hash_config(old_config))

    def test_incompatible_csv_and_existing_artifacts_are_not_overwritten(self):
        sweep = load_module('four_model_sweep_protection_test', 'experiments/run_model_sweep.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / 'results.csv'
            csv_path.write_text('old,header\nold,data\n', encoding='utf-8')
            with patch.object(sweep, 'MASTER_RESULTS_CSV', csv_path):
                with self.assertRaisesRegex(ValueError, 'Incompatible results header'):
                    sweep.update_master_csv('id', {'EVAL_USERS': 400}, [{'users': 200}])
                with patch.object(sweep, 'run_subprocess') as run:
                    with self.assertRaisesRegex(ValueError, 'Incompatible results header'):
                        sweep.main()
                    run.assert_not_called()
            self.assertEqual(csv_path.read_text(encoding='utf-8'), 'old,header\nold,data\n')

            config = sweep.build_combinations(sweep.PARAM_GRID)[0]
            config_id = sweep.hash_config(config)
            archive = root / f'encoder_{config_id}.keras'
            archive.write_bytes(b'old model')
            with patch.object(sweep, 'EMBEDDING_DATA_DIR', root), \
                  patch.object(sweep, 'MODEL_DIR', root), \
                  patch.object(sweep, 'ANALYSIS_RESULTS_DIR', root), \
                 patch.object(sweep, 'OVERRIDE_FILE', root / 'override.json'), \
                 patch.object(sweep, 'REGISTRY_FILE', root / 'registry.json'), \
                 patch.object(sweep, 'build_combinations', return_value=[config]), \
                 patch.object(sweep, 'run_subprocess') as run:
                with self.assertRaisesRegex(RuntimeError, 'Sweep failed'):
                    sweep.main()
                run.assert_not_called()
            self.assertEqual(archive.read_bytes(), b'old model')
            self.assertFalse((root / 'override.json').exists())

    def test_sweep_entry_point_and_resume(self):
        code = """
import json, os, runpy, subprocess, sys
from pathlib import Path
original_run = subprocess.run
def fake_run(command, *args, **kwargs):
    script = next((str(c) for c in command if str(c).endswith(('step1_prepare_dataset.py', 'step2_train_model.py'))), None)
    if script is None:
        return original_run(command, *args, **kwargs)
    import config
    data = config.ANALYSIS_RESULTS_DIR
    config = json.loads(config.OVERRIDE_FILE.read_text(encoding='utf-8'))
    assert config['EVAL_USERS'] == 400
    if script.endswith('step2_train_model.py'):
        from shared_logic.biometrics.model_metadata import model_metadata_path
        model_path = Path(command[command.index('--output') + 1])
        model_path.write_bytes(b'model')
        model_metadata_path(model_path).write_bytes(b'metadata')
        (data / 'open_set_results.json').write_text('[{"users": 200}]', encoding='utf-8')
    return subprocess.CompletedProcess(command, 0)
subprocess.run = fake_run
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {k: v for k, v in os.environ.items() if not k.startswith('KDB_')}
            env['KDB_PROJECT_ROOT'] = str(root)
            result = subprocess.run(
                [sys.executable, '-c', code, str(ROOT / 'experiments/run_model_sweep.py')],
                cwd=ROOT, env=env, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            workspace = root / 'results' / 'models'
            registry = json.loads((root / 'results' / 'models' / 'sweep_registry.json').read_text(encoding='utf-8'))
            self.assertEqual(len(registry), 9)
            self.assertTrue(all(entry['status'] == 'completed' for entry in registry.values()))
            self.assertEqual(len(list(workspace.glob('encoder_*.keras'))), 9)
            resumed = subprocess.run(
                [sys.executable, '-c', code, str(ROOT / 'experiments/run_model_sweep.py')],
                cwd=ROOT, env=env, text=True, capture_output=True,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertEqual(resumed.stdout.count('SKIPPING'), 9)

    def test_disjoint_200_user_splits_and_insufficient_participants(self):
        prepare = load_module('four_model_prepare_test', 'verification_model/step1_prepare_dataset.py')
        timing = np.ones((10, 3), dtype=np.float32)
        keys = np.ones(10, dtype=np.int16)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [str(root / f'{i}_data.txt') for i in range(401)]
            with patch.object(prepare, 'EMBEDDING_DATA_DIR', root), \
                 patch.object(prepare, 'TRAIN_DATA_PATH', root / 'train.npz'), \
                 patch.object(prepare, 'VALIDATION_DATA_PATH', root / 'eval_val.npz'), \
                 patch.object(prepare, 'EVALUATION_DATA_PATH', root / 'eval_test.npz'), \
                 patch.object(prepare, 'META_PATH', root / 'meta.joblib'), \
                 patch.object(prepare, 'EVAL_USERS', 400), \
                 patch.object(prepare, 'TRAIN_USERS', 1), \
                 patch.object(prepare, 'MAX_SECTION_LEN', 10), \
                 patch.object(prepare.glob, 'glob', return_value=paths), \
                 patch.object(prepare, 'read_sections', return_value=[(timing, keys)] * 10):
                prepare.main()
                meta = joblib.load(root / 'meta.joblib')
                train_ids = set(meta['train_user_ids'])
                val_ids = set(meta['val_user_ids'])
                test_ids = set(meta['test_user_ids'])
                self.assertEqual((len(train_ids), len(val_ids), len(test_ids)), (1, 200, 200))
                self.assertFalse(train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
                for name in ('eval_val.npz', 'eval_test.npz'):
                    with np.load(root / name) as archive:
                        self.assertEqual(len(np.unique(archive['user'])), 200)

                with patch.object(prepare.glob, 'glob', return_value=paths[:399]):
                    with self.assertRaisesRegex(ValueError, 'Expected 400 distinct evaluation participants.*found 399'):
                        prepare.main()
                with patch.object(prepare.glob, 'glob', return_value=paths[:400]):
                    with self.assertRaisesRegex(ValueError, 'No training participants'):
                        prepare.main()

    def test_duplicate_participant_files_do_not_count_as_users(self):
        prepare = load_module('four_model_duplicates_test', 'verification_model/step1_prepare_dataset.py')
        with patch.object(prepare, 'read_sections', return_value=[1] * 10):
            users = prepare.collect_users(['1_a.txt', '1_b.txt', '2_a.txt'], 3, 10)
        self.assertEqual([user_id for user_id, _ in users], ['1', '2'])

    def test_top1_gallery_has_200_users(self):
        train = load_module('four_model_gallery_test', 'verification_model/step2_train_model.py')
        users = np.repeat(np.arange(200), 2)
        embeddings = np.repeat(np.eye(200), 2, axis=0)
        with patch.object(train, 'BOOTSTRAP_SAMPLES', 2):
            result, _ = train.evaluate_open_set(embeddings, users, 1, 1, np.random.default_rng(42))
        self.assertEqual(result['users'], 200)
        self.assertEqual(result['chance_top1'], 0.005)
        self.assertEqual(result['top1_mean'], 1.0)


if __name__ == '__main__':
    unittest.main()
