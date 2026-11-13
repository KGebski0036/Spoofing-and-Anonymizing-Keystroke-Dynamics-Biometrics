import argparse
import ipaddress
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import uuid
import math
from pathlib import PurePosixPath, Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic import experiment_schedule as schedule
from shared_logic.model_metadata import file_sha256, model_metadata_path

env = os.environ.copy()
env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(CODE_ROOT), env.get('PYTHONPATH'))))


REMOTE_UPLOAD = """\
import json, os, sys
from pathlib import Path

os.umask(0o077)
directory = Path(sys.argv[1])
directory.mkdir(mode=0o700, parents=True, exist_ok=False)
for name, contents in json.load(sys.stdin).items():
    with (directory / name).open('x', encoding='utf-8') as file:
        file.write(contents)
"""

def save_json(path, data):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, allow_nan=False)

def validate_config(config):
    users = config['target_user_ids']
    phrases = config['phrases']
    seeds = config['trial_seeds']
    max_len = config['max_section_len']
    model_path = Path(config['model_path'])
    fingerprints = (
        (model_path, 'model_sha256'),
        (model_metadata_path(model_path), 'model_metadata_sha256'),
        (EVALUATION_DATA_PATH, 'evaluation_data_sha256'),
        (META_PATH, 'evaluation_metadata_sha256'),
    )
    for path, key in fingerprints:
        if file_sha256(path) != config[key]:
            raise ValueError(f'Artifact {path} does not match the attack manifest ({key}).')
    
    if len(users) < 2 or len(set(users)) != len(users) or any(type(user) is not int or user <= 0 for user in users):
        raise ValueError('Select at least two distinct positive integer target user IDs.')
        
    if set(users) & set(config['calibration_user_ids']):
        raise ValueError('Targets must exclude calibration users.')
        
    if config['enrollment_sections'] != ENROLLMENT_SIZE:
        raise ValueError(f"Targets must use {ENROLLMENT_SIZE} enrollment sections (manifest defined {config['enrollment_sections']}).")
        
    allowed = set('abcdefghijklmnopqrstuvwxyz0123456789 ')
    if (not phrases or any(len(text) <= max_len or not set(text) <= allowed for text in phrases)
            or len({text[:max_len] for text in phrases}) != len(phrases)):
        raise ValueError(f'Phrases must be longer than {max_len} lowercase ASCII characters, with distinct first {max_len} characters.')
        
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Trial seeds must be distinct integers.')
        
    return config


def ssh_command(host, command, timeout=SSH_TIMEOUT, input_data=None):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                           host, shlex.join(command)],
                          input=input_data, capture_output=True, text=True,
                          timeout=timeout, check=True)


def wait_ready(process, timeout):
    messages = queue.Queue()

    def read_until_ready():
        lines = []
        for line in process.stdout:
            if line.strip() == 'SERVER_READY':
                messages.put(('ready', None))
                return
            lines.append(line)
            lines = lines[-50:]
        messages.put(('failed', ''.join(lines)))

    threading.Thread(target=read_until_ready, daemon=True).start()
    try:
        state, detail = messages.get(timeout=timeout)
    except queue.Empty as error:
        raise TimeoutError('Host verifier did not become ready.') from error
    if state != 'ready':
        raise RuntimeError(f'Host verifier exited before readiness: {detail}')


def trial_matrix(config):
    users = config['target_user_ids']
    
    for target_user in users:
        for phrase_index, text in enumerate(config['phrases']):
            for seed in config['trial_seeds']:
                
                yield {
                    'trial_id': f'target_profile-u{target_user}-p{phrase_index}-s{seed}',
                    'condition': 'target_profile', 
                    'target_user': target_user, 
                    'source_user': target_user,
                    'phrase_index': phrase_index, 
                    'seed': seed, 
                    'text': text
                }
                
                yield {
                    'trial_id': f'dumb_bot-u{target_user}-p{phrase_index}-s{seed}',
                    'condition': 'dumb_bot', 
                    'target_user': target_user, 
                    'source_user': 'bot',
                    'phrase_index': phrase_index, 
                    'seed': seed, 
                    'text': text
                }

                for source_user in users:
                    if source_user == target_user:
                        continue 
                        
                    yield {
                        'trial_id': f'other_user-u{target_user}-src{source_user}-p{phrase_index}-s{seed}',
                        'condition': 'other_user', 
                        'target_user': target_user, 
                        'source_user': source_user,
                        'phrase_index': phrase_index, 
                        'seed': seed, 
                        'text': text
                    }

def create_artifacts(config, run_dir):
    profiles, centroids = {}, {}
    
    bot_profile = {
        'user_id': -1, 
        'enrollment_rows': [],
        'mu_hold': float(math.log1p(100)), 
        'sigma_hold': 0.0,
        'mu_flight': float(math.log1p(100 + 500)), 
        'sigma_flight': 0.0,
        'holds': [100.0], 
        'flights': [100.0], 
        'holds_by_key': {}, 
        'flights_by_pair': {}
    }
    bot_path = run_dir / 'profile_bot.json'
    bot_path.write_text(json.dumps(bot_profile), encoding='utf-8')
    profiles['bot'] = bot_profile

    for user in config['target_user_ids']:
        profile_path = run_dir / f'profile_{user}.json'
        subprocess.run([sys.executable, str(PROFILE_SCRIPT), '--user', str(user),
                        '--model', config['model_path'], '--output', str(profile_path)],
                       env=env, check=True, timeout=START_TIMEOUT)
        
        profiles[user] = json.loads(profile_path.read_text(encoding='utf-8'))
        if profiles[user]['user_id'] != user:
            raise ValueError(f'Profile provenance mismatch for user {user}.')
        for key in ('model_sha256', 'model_metadata_sha256',
                    'evaluation_data_sha256', 'evaluation_metadata_sha256'):
            if profiles[user].get(key) != config[key]:
                raise ValueError(f'Profile artifact mismatch for user {user}: {key}.')
            
        centroid_path = run_dir / f'centroid_{user}.npy'
        subprocess.run([sys.executable, str(CENTROID_SCRIPT), '--user', str(user),
                        '--model', config['model_path'], '--output', str(centroid_path)],
                       env=env, check=True, timeout=START_TIMEOUT)
                        
        if not centroid_path.is_file():
            raise FileNotFoundError(
                f'Centroid generator {CENTROID_SCRIPT} exited successfully but did not create '
                f'{centroid_path} for user {user}.'
            )
        centroids[user] = centroid_path
        
    return profiles, centroids


def upload_artifacts(args, run_dir, profiles):
    paths = [run_dir / f'profile_{user}.json' for user in profiles]
    payload = {path.name: path.read_text(encoding='utf-8') for path in paths}
    remote_dir = str(PurePosixPath(args.pi_data_dir) / run_dir.name)
    ssh_command(args.pi_ssh, ['python3', '-c', REMOTE_UPLOAD, remote_dir],
                input_data=json.dumps(payload))
    return remote_dir


def execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids):
    user, source, seed = trial['target_user'], trial['source_user'], trial['seed']
    events = schedule.generate(trial['text'], profiles[source], seed, 'empirical')
    max_len = config['max_section_len']
    expected_keys = [event['key'] for event in events[:max_len]]
    result_path = run_dir / f'{trial["trial_id"]}.json'
    
    receiver_trace = run_dir / f'{trial["trial_id"]}_receiver.json'
    sender_trace = run_dir / f'{trial["trial_id"]}_sender.json'
    evaluation_output = run_dir / f'{trial["trial_id"]}_evaluation.json'
    
    command = [sys.executable, '-u', str(VERIFIER_SCRIPT), '--user', str(user),
               '--centroid', str(centroids[user]), '--trial-id', trial['trial_id'],
               '--config', str(args.config), '--model', config['model_path'],
               '--result', str(result_path), '--expected-keys-stdin']
    
    command.extend(['--trace', str(receiver_trace)])
        
    process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    try:
        process.stdin.write(json.dumps(expected_keys))
        process.stdin.close()
        process.stdin = None
        wait_ready(process, START_TIMEOUT)
        
        remote_input = str(PurePosixPath(remote_dir) / f'profile_{source}.json')
        remote_script = args.pi_script
        remote_command = ['timeout', '--signal=TERM', '--kill-after=5', str(TRIAL_TIMEOUT - 15),
                          'python3', remote_script,
                          '--profile', remote_input, '--seed', str(seed), '--trial-id', trial['trial_id'],
                          '--host', args.host_ip, '--text', trial['text'], '--max-len', str(max_len)]
                          
        remote_command.extend(['--trace', str(PurePosixPath(remote_dir) / f'{trial["trial_id"]}_sender.json')])
            
        ssh_command(args.pi_ssh, remote_command, timeout=TRIAL_TIMEOUT)
        output, _ = process.communicate(timeout=TRIAL_TIMEOUT)
        
        if process.returncode:
            raise RuntimeError(f'Verifier exited {process.returncode}: {output}')
            
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result['trial_id'] != trial['trial_id'] or result['target_user_id'] != user or result['event_count'] != len(expected_keys):
            raise ValueError('Verifier result does not match the expected trial.')
        
        sender_filename = f"{trial['trial_id']}_sender.json"
        remote_trace_path = f"{args.pi_ssh}:{str(PurePosixPath(remote_dir) / sender_filename)}"
        subprocess.run(['scp', '-o', 'BatchMode=yes', remote_trace_path, str(sender_trace)], 
                       check=True, capture_output=True, text=True, timeout=SSH_TIMEOUT)
        
        evaluate_command = [
            sys.executable, str(EVALUATE_ONLINE_SCRIPT),
            '--sender', str(sender_trace),
            '--receiver', str(receiver_trace),
            '--config', str(args.config),
            '--model', config['model_path'],
            '--centroid', str(centroids[user]),
            '--output', str(evaluation_output)
        ]
        
        subprocess.run(evaluate_command, env=env, check=True)
        
        online_eval = json.loads(evaluation_output.read_text(encoding='utf-8'))
        result['score_delta'] = online_eval['score_delta']
        result['online_evaluation_path'] = str(evaluation_output)
        
        return result
        
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout:
            process.stdout.close()


def summarize(records, planned, threshold):
    conditions = {}
    for record in records:
        group = conditions.setdefault(record['condition'], {'completed': 0, 'failed': 0, 'above_reference': 0})
        if record['status'] == 'completed':
            group['completed'] += 1
            group['above_reference'] += int(record['score'] >= threshold)
        else:
            group['failed'] += 1
    return {'planned': planned, 'recorded': len(records), 'unattempted': planned - len(records),
            'conditions': conditions, 'threshold': threshold,
            'threshold_note': 'Exploratory offline threshold; not hardware-calibrated or genuine-user accuracy.'}


def append_record(path, record):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, 'a', encoding='utf-8') as file:
        file.write(json.dumps(record, allow_nan=False) + '\n')


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run online Raspberry Pi verification trials from Windows.')
    parser.add_argument('--config', type=Path, required=True, help='Path to the attack manifest.')
    parser.add_argument('--pi-ssh', required=True, help='Preconfigured SSH user and hostname.')
    parser.add_argument('--pi-script', required=True, help='Absolute POSIX path to send_usb_keystrokes.py on the Pi.')
    parser.add_argument('--pi-data-dir', help='Private Pi directory (default: spoofing-private beside the Pi repository).')
    parser.add_argument('--host-ip', required=True, help='Windows IPv4 address reachable from the Pi.')
    parser.add_argument('--max-trials', type=int, help='Run only the first N trials for a pilot.')
    args = parser.parse_args()
    
    if args.pi_data_dir is None:
        repo_root = PurePosixPath(args.pi_script).parent.parent.parent
        args.pi_data_dir = str(repo_root.parent / 'spoofing-private')
    if not PurePosixPath(args.pi_script).is_absolute() or not PurePosixPath(args.pi_data_dir).is_absolute():
        parser.error('Pi paths must be absolute POSIX paths.')
    if args.max_trials is not None and args.max_trials <= 0:
        parser.error('--max-trials must be positive.')
    try:
        ipaddress.IPv4Address(args.host_ip)
    except ipaddress.AddressValueError as error:
        parser.error(str(error))
        
    return args


def setup_run_environment(args, config):
    ATTACK_RESULTS_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_dir = ATTACK_RESULTS_DIR / f'run-{uuid.uuid4().hex}'
    run_dir.mkdir(mode=0o700)
    try:
        profiles, centroids = create_artifacts(config, run_dir)
        remote_dir = upload_artifacts(args, run_dir, profiles)
        return run_dir, remote_dir, profiles, centroids
    except (Exception, KeyboardInterrupt) as error:
        detail = {'stage': 'setup', 'error': str(error)}
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            detail['stderr'] = error.stderr
        save_json(run_dir / 'setup_failure.json', detail)
        print(f'Setup failed; details: {run_dir}', flush=True)
        if 'stderr' in detail:
            print(f"Subprocess stderr:\n{detail['stderr']}", file=sys.stderr, flush=True)
        raise


def run_all_trials(args, config, run_dir, remote_dir, profiles, centroids):
    threshold = config['calibration_threshold']
    trials = list(trial_matrix(config))
    if args.max_trials is not None:
        trials = trials[:args.max_trials]
        
    manifest = {'config': config, 'run_id': run_dir.name, 'remote_dir': remote_dir,
                'host_ip': args.host_ip, 'pi_ssh': args.pi_ssh,
                'planned_trials': len(trials),
                'threshold': threshold, 'python_version': sys.version}
    save_json(run_dir / 'manifest.json', manifest)
    
    records = []
    try:
        for trial in trials:
            record = {key: value for key, value in trial.items() if key != 'text'}
            start = time.monotonic()
            try:
                result = execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids)
                record.update({
                    'status': 'completed', 
                    'score': result['score'],
                    'event_count': result['event_count'],
                    'elapsed_seconds': time.monotonic() - start,
                    'score_delta': result.get('score_delta'),
                    'online_evaluation_path': result.get('online_evaluation_path')
                })
            except (Exception, KeyboardInterrupt) as error:
                record.update({'status': 'failed', 'error': str(error),
                               'elapsed_seconds': time.monotonic() - start})
                if isinstance(error, subprocess.CalledProcessError) and error.stderr:
                    record['stderr'] = error.stderr
                records.append(record)
                append_record(run_dir / 'trials.jsonl', record)
                if 'stderr' in record:
                    print(f"Subprocess stderr:\n{record['stderr']}", file=sys.stderr, flush=True)
                raise
                
            records.append(record)
            append_record(run_dir / 'trials.jsonl', record)
            print(f"{record['trial_id']}: {record['score']:.6f}", flush=True)
    finally:
        save_json(run_dir / 'summary.json', summarize(records, len(trials), threshold))
        print(f'Results: {run_dir}', flush=True)


def main():
    args = parse_arguments()
    config = validate_config(json.loads(args.config.read_text(encoding='utf-8')))
    run_dir, remote_dir, profiles, centroids = setup_run_environment(args, config)
    run_all_trials(args, config, run_dir, remote_dir, profiles, centroids)


if __name__ == '__main__':
    main()