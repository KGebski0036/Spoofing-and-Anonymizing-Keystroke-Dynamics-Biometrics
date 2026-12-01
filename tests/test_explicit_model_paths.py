import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExplicitModelPathTests(unittest.TestCase):
    def test_required_hil_cli_arguments(self):
        cases = [
            ('prepare', 'spoofing_evaluation/prepare_hil_campaign.py',
             'main', ['--model', 'model.keras', '--output', 'manifest.json'], ('--model', '--output')),
            ('profile', 'spoofing_evaluation/build_attacker_profile.py',
             'main', ['--model', 'model.keras', '--output', 'profile.json'], ('--model', '--output')),
            ('centroid', 'verification_model/enroll_user.py',
             'parse_arguments', ['--model', 'model.keras'], ('--model',)),
            ('server', 'verification_model/verification_server.py',
             'parse_arguments', ['--model', 'model.keras', '--config', 'manifest.json'], ('--model', '--config')),
            ('offline', 'spoofing_evaluation/evaluate_offline_spoofing.py',
             'parse_arguments', ['--model', 'model.keras', '--config', 'manifest.json',
                                 '--profile', 'profile.json', '--text', 'example'], ('--model', '--config')),
            ('online', 'spoofing_evaluation/evaluate_hil_traces.py',
             'parse_arguments', ['--model', 'model.keras', '--config', 'manifest.json',
                                 '--sender', 'sender.json', '--receiver', 'receiver.json',
                                 '--centroid', 'centroid.npy'], ('--model', '--config')),
            ('orchestrator', 'experiments/run_hil_campaign.py',
             'parse_arguments', ['--config', 'manifest.json', '--pi-ssh', 'pi',
                                 '--pi-script', '/repo/hardware/raspberry_pi/hil_injector/inject_usb_keystrokes.py',
                                 '--host-ip', '127.0.0.1'], ('--config',)),
        ]
        for name, path, entrypoint, args, required in cases:
            module = load(f'explicit_{name}', path)
            for flag in required:
                with self.subTest(script=name, flag=flag):
                    index = args.index(flag)
                    missing = args[:index] + args[index + 2:]
                    stderr = io.StringIO()
                    with patch.object(sys, 'argv', [name, *missing]), contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as error:
                            getattr(module, entrypoint)()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(flag, stderr.getvalue())

    def test_training_requires_output_or_explicit_encoder(self):
        train = load('explicit_train', 'verification_model/step2_train_model.py')
        for args in ([], ['--encoder', 'model.keras', '--output', 'other.keras']):
            with self.subTest(args=args), patch.object(sys, 'argv', ['train', *args]), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    train.parse_args()
        for args, field in ((['--output', 'new.keras'], 'output'), (['--encoder', 'old.keras'], 'encoder')):
            with patch.object(sys, 'argv', ['train', *args]):
                self.assertEqual(getattr(train.parse_args(), field), Path(args[1]))

    def test_orchestrator_passes_manifest_and_model_to_children(self):
        orchestrator = load('explicit_orchestrator_trial', 'experiments/run_hil_campaign.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(config=root / 'chosen.json', pi_script='/repo/send.py',
                                   pi_ssh='pi', host_ip='127.0.0.1')
            trial = {'target_user': 1, 'source_user': 1, 'seed': 0, 'text': 'a', 'trial_id': 'trial', 'condition': 'target_profile'}
            config = {'max_section_len': 1, 'model_path': str(root / 'chosen.keras')}
            (root / 'trial.json').write_text(json.dumps({
                'trial_id': 'trial', 'target_user_id': 1, 'event_count': 1, 'score': 0.5,
            }), encoding='utf-8')
            process = MagicMock()
            process.communicate.return_value = ('', None)
            process.returncode = 0
            process.poll.return_value = 0
            commands = []

            def fake_run(command, **kwargs):
                commands.append(command)
                if '--output' in command:
                    Path(command[command.index('--output') + 1]).write_text('{"score_delta": 0.1}', encoding='utf-8')

            with patch.object(orchestrator.schedule, 'generate', return_value=[{'key': 66}]), \
                 patch.object(orchestrator.subprocess, 'Popen', return_value=process) as popen, \
                 patch.object(orchestrator.subprocess, 'run', side_effect=fake_run), \
                 patch.object(orchestrator, 'wait_ready'), patch.object(orchestrator, 'ssh_command'):
                orchestrator.execute_trial(args, config, root, '/remote', trial, {1: {}}, {1: root / 'centroid.npy'}, {}, {1: 'salt'})
            for command in (popen.call_args.args[0], commands[-1]):
                self.assertEqual(command[command.index('--config') + 1], str(args.config))
                self.assertEqual(command[command.index('--model') + 1], config['model_path'])


if __name__ == '__main__':
    unittest.main()
