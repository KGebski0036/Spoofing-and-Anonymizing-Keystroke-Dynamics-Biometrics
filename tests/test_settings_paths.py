import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    'CODE_ROOT', 'PROJECT_ROOT', 'VERIFICATION_DIR', 'KEYSTROKE_DATA_DIR',
    'EMBEDDING_DATA_DIR', 'TRAIN_DATA_PATH', 'VALIDATION_DATA_PATH',
    'EVALUATION_DATA_PATH', 'META_PATH', 'ATTACK_RESULTS_DIR',
    'OVERRIDE_FILE', 'REGISTRY_FILE', 'MASTER_RESULTS_CSV',
    'VERIFIER_SCRIPT', 'HID_PATH', 'MAX_SECTION_LEN', 'EVAL_USERS',
)
PROBE = (
    'import json,sys; import config; '
    'print(json.dumps({k:str(getattr(config,k)) for k in json.loads(sys.argv[2])}))'
)


class SettingsPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('KDB_')}

    def probe(self, cwd, env=None):
        return subprocess.run(
            [sys.executable, '-c', PROBE, str(ROOT), json.dumps(NAMES)],
            cwd=cwd, env=env or self.env, capture_output=True, text=True,
        )

    def test_defaults_are_independent_of_working_directory(self):
        result = self.probe(self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        values = json.loads(result.stdout)
        self.assertEqual(values['PROJECT_ROOT'], str(ROOT))
        self.assertEqual(values['META_PATH'], str(ROOT / 'data' / 'processed_tensors' / 'meta.joblib'))
        self.assertEqual(values['EVAL_USERS'], '400')

    def test_environment_paths_propagate_to_nested_subprocess(self):
        env = self.env.copy()
        env.update({
            'KDB_PROJECT_ROOT': str(self.root),
            'KDB_EMBEDDING_DATA_DIR': 'custom data',
            'KDB_META_PATH': str(self.root / 'other meta.joblib'),
        })
        first = self.probe(ROOT, env)
        second = self.probe(self.root, env)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        values = json.loads(first.stdout)
        self.assertEqual(values, json.loads(second.stdout))
        self.assertEqual(values['CODE_ROOT'], str(ROOT))
        self.assertEqual(values['EMBEDDING_DATA_DIR'], str(self.root / 'custom data'))
        self.assertEqual(values['TRAIN_DATA_PATH'], str(self.root / 'custom data' / 'train.npz'))
        self.assertEqual(values['META_PATH'], str(self.root / 'other meta.joblib'))

        nested_code = (
            'import subprocess,sys; '
            'p=subprocess.run([sys.executable,"-c",sys.argv[1],sys.argv[2],sys.argv[3]],'
            'capture_output=True,text=True,cwd=sys.argv[4]); '
            'sys.stdout.write(p.stdout); sys.stderr.write(p.stderr); sys.exit(p.returncode)'
        )
        nested = subprocess.run(
            [sys.executable, '-c', nested_code, PROBE, str(ROOT), json.dumps(NAMES), str(self.root)],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        self.assertEqual(nested.returncode, 0, nested.stderr)
        self.assertEqual(json.loads(nested.stdout), values)

    def test_evaluation_override_propagates(self):
        env = self.env.copy()
        env['KDB_PROJECT_ROOT'] = str(self.root)
        override = self.root / 'results' / 'private' / 'sweep_override.json'
        override.parent.mkdir(parents=True)
        override.write_text(json.dumps({'EVAL_USERS': 400}), encoding='utf-8')
        first = self.probe(ROOT, env)
        second = self.probe(self.root, env)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        values = json.loads(first.stdout)
        self.assertEqual(values, json.loads(second.stdout))
        self.assertEqual(values['EMBEDDING_DATA_DIR'], str(self.root / 'data' / 'processed_tensors'))
        self.assertEqual(values['OVERRIDE_FILE'], str(override))
        self.assertEqual(values['REGISTRY_FILE'], str(self.root / 'results' / 'models' / 'sweep_registry.json'))
        self.assertEqual(values['MASTER_RESULTS_CSV'], str(self.root / 'results' / 'models' / 'sweep_master_results.csv'))
        self.assertEqual(values['EVAL_USERS'], '400')

    def test_orchestrator_passes_environment_to_child_from_another_directory(self):
        env = self.env.copy()
        env['KDB_EMBEDDING_DATA_DIR'] = str(self.root / 'model data')
        env['TF_CPP_MIN_LOG_LEVEL'] = '3'
        script = ROOT / 'experiments' / 'run_hil_campaign.py'
        code = (
            'import importlib.util,json,subprocess,sys; '
            's=importlib.util.spec_from_file_location("orchestrator",sys.argv[1]); '
            'm=importlib.util.module_from_spec(s); s.loader.exec_module(m); '
            'p=subprocess.run([sys.executable,"-c",sys.argv[2],sys.argv[3],sys.argv[4]],'
            'env=m.env,cwd=sys.argv[5],text=True,capture_output=True); '
            'sys.stdout.write(p.stdout); sys.stderr.write(p.stderr); sys.exit(p.returncode)'
        )
        result = subprocess.run(
            [sys.executable, '-c', code, str(script), PROBE, str(ROOT),
             json.dumps(NAMES), str(self.root)],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['META_PATH'], str(self.root / 'model data' / 'meta.joblib'))

    def test_invalid_path_and_override_fail_explicitly(self):
        env = self.env.copy()
        env['KDB_META_PATH'] = ' '
        result = self.probe(self.root, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('KDB_META_PATH must be a non-empty path', result.stderr)

        override = self.root / 'override.json'
        env.pop('KDB_META_PATH')
        env['KDB_OVERRIDE_FILE'] = str(override)
        override.write_text('{invalid', encoding='utf-8')
        result = self.probe(self.root, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('JSONDecodeError', result.stderr)

        override.write_text(json.dumps({'META_PATH': 'bad'}), encoding='utf-8')
        result = self.probe(self.root, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid sweep override keys', result.stderr)

        override.write_text(json.dumps({'MAX_SECTION_LEN': '60'}), encoding='utf-8')
        result = self.probe(self.root, env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Invalid value for MAX_SECTION_LEN', result.stderr)

        override.write_text(json.dumps({'MAX_SECTION_LEN': 60}), encoding='utf-8')
        result = self.probe(self.root, env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['MAX_SECTION_LEN'], '60')


if __name__ == '__main__':
    unittest.main()
