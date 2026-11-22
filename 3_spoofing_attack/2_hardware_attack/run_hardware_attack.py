import pandas as pd
import csv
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
import secrets
from pathlib import PurePosixPath, Path
import joblib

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

def extract_raw_schedule(user_index, required_length, phrase_idx=0):
    meta = joblib.load(META_PATH)
    aalto_id = meta['test_user_ids'][user_index]
    
    path = KEYSTROKE_DATA_DIR / f"{aalto_id}_keystrokes.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku surowych danych: {path}")
        
    df = pd.read_csv(path, sep='\t', encoding='latin-1', quoting=csv.QUOTE_NONE, on_bad_lines='skip')
    df['PRESS_TIME'] = pd.to_numeric(df['PRESS_TIME'], errors='coerce')
    df['RELEASE_TIME'] = pd.to_numeric(df['RELEASE_TIME'], errors='coerce')
    df['KEYCODE'] = pd.to_numeric(df['KEYCODE'], errors='coerce')
    df = df.dropna(subset=['PRESS_TIME', 'RELEASE_TIME', 'KEYCODE'])
    
    valid_events = []
    last_release_time = 0.0
    
    groups = list(df.groupby('TEST_SECTION_ID', sort=False))
    start_group = ENROLLMENT_SIZE + phrase_idx * 3
    
    for section_id, section in groups[start_group:]:
        section = section.sort_values(['PRESS_TIME', 'KEYSTROKE_ID'])
        
        typed_string = []
        section_events = []
        start_time = None
        
        for _, row in section.iterrows():
            code = int(row['KEYCODE'])
            letter = str(row['LETTER'])
            
            if start_time is None:
                start_time = float(row['PRESS_TIME'])
                
            if code == 8: # Backspace
                if typed_string:
                    typed_string.pop()
                    section_events.pop()
            elif code in (16, 20): # Ignoruj SHIFT i CAPS_LOCK
                continue
            # Akceptujemy tylko pojedyncze znaki, omijając nazwy klawiszy (np. "Insert", "Enter")
            elif len(letter) == 1 and (letter.isalpha() or letter.isdigit() or letter == ' '):
                char = letter.lower()
                typed_string.append(char)
                
                # Zamiast ufać kodom JS z bazy (które psują np. numpad), wyliczamy je sztywno pod model
                if char == ' ':
                    target_code = 33
                elif char.isdigit():
                    target_code = ord(char) + 1
                else:
                    target_code = ord(char.upper()) + 1
                
                offset = last_release_time + 400.0 if valid_events else 0.0
                
                section_events.append({
                    'key': target_code,
                    'press_ms': float(row['PRESS_TIME'] - start_time) + offset,
                    'release_ms': float(row['RELEASE_TIME'] - start_time) + offset
                })
        
        valid_events.extend(section_events)
        if valid_events:
            last_release_time = valid_events[-1]['release_ms']
            
        if len(valid_events) >= required_length:
            return valid_events[:required_length]
            
    raise ValueError(f"Użytkownik u{aalto_id} nie ma wystarczająco dużo znaków do sklejania {required_length} zdarzeń.")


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
            
            yield {
                'trial_id': f'genuine_playback-u{target_user}-p{phrase_index}',
                'condition': 'genuine_playback', 
                'target_user': target_user, 
                'source_user': target_user,
                'phrase_index': phrase_index, 
                'seed': 0, 
                'text': text
            }
            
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
    profiles, centroids, raw_schedules, salts = {}, {}, {}, {}
    
    bot_profile = {
        'user_id': -1, 
        'profile_rows': [],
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
            
        salt = secrets.token_hex(32)
        salts[user] = salt

        centroid_path = run_dir / f'centroid_{user}.npy'
        subprocess.run([sys.executable, str(CENTROID_SCRIPT), '--user', str(user),
                        '--model', config['model_path'], '--output', str(centroid_path),
                        '--salt', salt],
                       env=env, check=True, timeout=START_TIMEOUT)
                        
        if not centroid_path.is_file():
            raise FileNotFoundError(
                f'Centroid generator {CENTROID_SCRIPT} exited successfully but did not create '
                f'{centroid_path} for user {user}.'
            )
        centroids[user] = centroid_path

        for phrase_idx, text in enumerate(config['phrases']):
            try:
                raw_events = extract_raw_schedule(user, config['max_section_len'], phrase_idx)
                raw_path = run_dir / f'raw_schedule_u{user}_p{phrase_idx}.json'
                raw_path.write_text(json.dumps(raw_events), encoding='utf-8')
                raw_schedules[(user, text)] = raw_path
            except ValueError as e:
                print(f"[!] {e}")
                
    save_json(run_dir / 'user_salts.json', {str(u): s for u, s in salts.items()})
    return profiles, centroids, raw_schedules, salts


def upload_artifacts(args, run_dir, profiles, raw_schedules):
    paths = [run_dir / f'profile_{user}.json' for user in profiles]
    paths.extend(raw_schedules.values())
    payload = {path.name: path.read_text(encoding='utf-8') for path in paths}
    remote_dir = str(PurePosixPath(args.pi_data_dir) / run_dir.name)
    ssh_command(args.pi_ssh, ['python3', '-c', REMOTE_UPLOAD, remote_dir],
                input_data=json.dumps(payload))
    return remote_dir


def execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids, raw_schedules, salts):
    user, source, seed = trial['target_user'], trial['source_user'], trial['seed']
    user_salt = salts[user]
    max_len = config['max_section_len']
    
    # Przechwytywanie prawidłowej sekwencji kluczy
    if trial['condition'] == 'genuine_playback':
        raw_path = raw_schedules.get((source, trial['text']))
        if not raw_path:
            raise ValueError("Brak fizycznego odtworzenia dla tej frazy w bazie Aalto.")
        events = json.loads(raw_path.read_text(encoding='utf-8'))
    else:
        events = schedule.generate(trial['text'], profiles[source], seed, 'empirical')
        
    expected_keys = [event['key'] for event in events[:max_len]]
    result_path = run_dir / f'{trial["trial_id"]}.json'
    receiver_trace = run_dir / f'{trial["trial_id"]}_receiver.json'
    sender_trace = run_dir / f'{trial["trial_id"]}_sender.json'
    evaluation_output = run_dir / f'{trial["trial_id"]}_evaluation.json'
    
    command = [sys.executable, '-u', str(VERIFIER_SCRIPT), '--user', str(user),
               '--centroid', str(centroids[user]), '--trial-id', trial['trial_id'],
               '--config', str(args.config), '--model', config['model_path'],
               '--result', str(result_path), '--expected-keys-stdin', '--trace', str(receiver_trace),
               '--salt', user_salt]
        
    process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        process.stdin.write(json.dumps(expected_keys))
        process.stdin.close()
        wait_ready(process, START_TIMEOUT)
        
        # Wywołanie Raspberry Pi z odpowiednią flagą
        remote_script = args.pi_script
        remote_command = ['timeout', '--signal=TERM', '--kill-after=5', str(TRIAL_TIMEOUT - 15),
                          'python3', remote_script, '--seed', str(seed), '--trial-id', trial['trial_id'],
                          '--host', args.host_ip, '--text', trial['text'], '--max-len', str(max_len),
                          '--trace', str(PurePosixPath(remote_dir) / f'{trial["trial_id"]}_sender.json')]
                          
        if trial['condition'] == 'genuine_playback':
            raw_name = f'raw_schedule_u{source}_p{trial["phrase_index"]}.json'
            remote_command.extend(['--raw-schedule', str(PurePosixPath(remote_dir) / raw_name)])
        else:
            remote_input = str(PurePosixPath(remote_dir) / f'profile_{source}.json')
            remote_command.extend(['--profile', remote_input])
            
        ssh_command(args.pi_ssh, remote_command, timeout=TRIAL_TIMEOUT)
        output, _ = process.communicate(timeout=TRIAL_TIMEOUT)
        
        if process.returncode:
            raise RuntimeError(f'Verifier exited {process.returncode}: {output}')
            
        result = json.loads(result_path.read_text(encoding='utf-8'))
        
        sender_filename = f"{trial['trial_id']}_sender.json"
        remote_trace_path = f"{args.pi_ssh}:{str(PurePosixPath(remote_dir) / sender_filename)}"
        subprocess.run(['scp', '-o', 'BatchMode=yes', remote_trace_path, str(sender_trace)], 
                       check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        subprocess.run([sys.executable, str(EVALUATE_ONLINE_SCRIPT), '--sender', str(sender_trace),
            '--receiver', str(receiver_trace), '--config', str(args.config), '--model', config['model_path'],
            '--centroid', str(centroids[user]), '--salt', user_salt, '--output', str(evaluation_output)],
            env=env, check=True)
        
        online_eval = json.loads(evaluation_output.read_text(encoding='utf-8'))
        result['score_delta'] = online_eval['score_delta']
        return result
        
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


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
        profiles, centroids, raw_schedules, salts = create_artifacts(config, run_dir)
        remote_dir = upload_artifacts(args, run_dir, profiles, raw_schedules)
        return run_dir, remote_dir, profiles, centroids, raw_schedules, salts
    except (Exception, KeyboardInterrupt) as error:
        detail = {'stage': 'setup', 'error': str(error)}
        save_json(run_dir / 'setup_failure.json', detail)
        raise

def run_all_trials(args, config, run_dir, remote_dir, profiles, centroids, raw_schedules, salts):
    threshold = config['calibration_threshold']
    trials = list(trial_matrix(config))
    if args.max_trials is not None:
        trials = trials[:args.max_trials]
        
    total_trials = len(trials)
    manifest = {'config': config, 'run_id': run_dir.name, 'remote_dir': remote_dir,
                'planned_trials': total_trials, 'threshold': threshold}
    save_json(run_dir / 'manifest.json', manifest)
    
    records = []
    try:
        for index, trial in enumerate(trials, start=1):
            record = {key: value for key, value in trial.items() if key != 'text'}
            start = time.monotonic()
            try:
                result = execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids, raw_schedules, salts)
                record.update({'status': 'completed', 'score': result['score'],
                               'event_count': result['event_count'], 'score_delta': result.get('score_delta')})
            except Exception as error:
                record.update({'status': 'failed', 'error': str(error)})
            records.append(record)
            append_record(run_dir / 'trials.jsonl', record)
            
            percent = (index / total_trials) * 100
            score_display = f"{record['score']:.6f}" if 'score' in record else "FAILED"
            print(f"\n[{index}/{total_trials} | {percent:.1f}%] {record['trial_id']}: {score_display}", flush=True)
    finally:
        save_json(run_dir / 'summary.json', summarize(records, len(trials), threshold))


def main():
    args = parse_arguments()
    config = validate_config(json.loads(args.config.read_text(encoding='utf-8')))
    run_dir, remote_dir, profiles, centroids, raw_schedules, salts = setup_run_environment(args, config)
    run_all_trials(args, config, run_dir, remote_dir, profiles, centroids, raw_schedules, salts)


if __name__ == '__main__':
    main()