import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / '3_spoofing_attack' / '3_diagnostic_and_analitic' / 'analyze_hil_results.py'
SPEC = importlib.util.spec_from_file_location('analyze_hil_results', SCRIPT)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


class HilAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write_run(self, name, threshold, rows, model_sha='a' * 64):
        run = self.root / name
        run.mkdir()
        (run / 'manifest.json').write_text(json.dumps({
            'threshold': threshold,
            'config': {'model_sha256': model_sha},
        }), encoding='utf-8')
        (run / 'trials.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
        )
        return run

    @staticmethod
    def trial(condition, status, score=None, score_delta=None):
        return {
            'trial_id': f'{condition}-trial',
            'condition': condition,
            'status': status,
            'score': score,
            'score_delta': score_delta,
        }

    def test_loads_runs_and_uses_each_runs_threshold(self):
        self.write_run('run-one', 0.5, [
            self.trial('target_profile', 'completed', 0.6, 0.02),
            self.trial('dumb_bot', 'failed'),
        ])
        self.write_run('run-two', 0.7, [
            self.trial('target_profile', 'completed', 0.6, -0.01),
        ])

        data = ANALYSIS.load_results(self.root)
        target = data[data['condition'].eq('target_profile')]
        self.assertEqual(target['accepted'].tolist(), [True, False])
        self.assertEqual(target['threshold'].tolist(), [0.5, 0.7])
        self.assertEqual(int(data['status'].eq('failed').sum()), 1)

    def test_summary_excludes_failed_trials_from_acceptance_denominator(self):
        self.write_run('run-one', 0.5, [
            self.trial('target_profile', 'completed', 0.6, 0.02),
            self.trial('target_profile', 'failed'),
        ])
        data = ANALYSIS.load_results(self.root)
        summary = ANALYSIS.summarize_results(data).iloc[0]
        self.assertEqual(summary['attempted'], 2)
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['failed'], 1)
        self.assertEqual(summary['acceptance_fraction'], 1.0)

    def test_rejects_missing_threshold(self):
        run = self.root / 'run-invalid'
        run.mkdir()
        (run / 'manifest.json').write_text('{}', encoding='utf-8')
        (run / 'trials.jsonl').write_text('', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Missing threshold'):
            ANALYSIS.load_results(self.root)

    def test_rejects_completed_trial_without_score(self):
        self.write_run('run-one', 0.5, [
            self.trial('target_profile', 'completed'),
        ])
        with self.assertRaisesRegex(ValueError, 'Completed trial has no score'):
            ANALYSIS.load_results(self.root)


if __name__ == '__main__':
    unittest.main()
