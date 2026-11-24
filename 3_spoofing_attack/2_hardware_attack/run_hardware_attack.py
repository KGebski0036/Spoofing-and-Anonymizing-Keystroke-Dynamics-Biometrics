import argparse
import csv
import ipaddress
import json
import math
import os
import queue
import secrets
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path, PurePosixPath

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic import experiment_schedule as schedule
from shared_logic.hitm_protocol import DEFAULT_CONTROL_PORT, MAX_DELTA_MS_CAP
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
        raise ValueError(
            f"Targets must use {ENROLLMENT_SIZE} enrollment sections (manifest defined {config['enrollment_sections']})."
        )

    allowed = set('abcdefghijklmnopqrstuvwxyz0123456789 ')
    if (not phrases or any(len(text) <= max_len or not set(text) <= allowed for text in phrases)
            or len({text[:max_len] for text in phrases}) != len(phrases)):
        raise ValueError(
            f'Phrases must be longer than {max_len} lowercase ASCII characters, with distinct first {max_len} characters.'
        )

    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Trial seeds must be distinct integers.')

    return config


def _parse_section_keystrokes(section):
    section = section.sort_values(['PRESS_TIME', 'KEYSTROKE_ID'])
    typed_string = []
    section_events = []
    start_time = None

    for _, row in section.iterrows():
        code = int(row['KEYCODE'])
        letter = str(row['LETTER'])

        if start_time is None:
            start_time = float(row['PRESS_TIME'])

        if code == 8:  # Backspace
            if typed_string:
                typed_string.pop()
                section_events.pop()
        elif code in (16, 20):  # Ignoruj SHIFT i CAPS_LOCK
            continue
        elif len(letter) == 1 and (letter.isalpha() or letter.isdigit() or letter == ' '):
            char = letter.lower()
            typed_string.append(char)

            if char == ' ':
                target_code = 33
            elif char.isdigit():
                target_code = ord(char) + 1
            else:
                target_code = ord(char.upper()) + 1

            section_events.append({
                'key': target_code,
                'press_ms': float(row['PRESS_TIME'] - start_time),
                'release_ms': float(row['RELEASE_TIME'] - start_time),
            })

    return section_events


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

    # Filtrujemy sekcje krótsze niż MIN_SECTION_KEYSTROKES (zgodnie z 1_prepare_embedding_data.py),
    # aby indeks ENROLLMENT_SIZE dokładnie odpowiadał rozłączności względem centroidu ofiary.
    valid_sections = []
    for _, section in df.groupby('TEST_SECTION_ID', sort=False):
        if len(section) < MIN_SECTION_KEYSTROKES:
            continue
        parsed = _parse_section_keystrokes(section)
        if len(parsed) >= MIN_SECTION_KEYSTROKES:
            valid_sections.append(parsed)

    start_group = ENROLLMENT_SIZE + phrase_idx * 3
    if start_group >= len(valid_sections):
        # Bezpieczny fallback w obrębie sekcji rozłącznych (zawsze >= ENROLLMENT_SIZE)
        start_group = ENROLLMENT_SIZE + phrase_idx
    if start_group < ENROLLMENT_SIZE or start_group >= len(valid_sections):
        raise ValueError(
            f"Użytkownik u{aalto_id} nie posiada sekcji rozłącznych z rejestracją "
            f"(dostępne={len(valid_sections)}, wymagany start>={ENROLLMENT_SIZE})."
        )

    valid_events = []
    last_release_time = 0.0
    for parsed_section in valid_sections[start_group:]:
        offset = last_release_time + 400.0 if valid_events else 0.0
        for item in parsed_section:
            valid_events.append({
                'key': item['key'],
                'press_ms': item['press_ms'] + offset,
                'release_ms': item['release_ms'] + offset,
            })
        if valid_events:
            last_release_time = valid_events[-1]['release_ms']
        if len(valid_events) >= required_length:
            return valid_events[:required_length]

    raise ValueError(f"Użytkownik u{aalto_id} nie ma wystarczająco dużo znaków do sklejania {required_length} zdarzeń.")


def ssh_command(host, command, timeout=SSH_TIMEOUT, input_data=None):
    return subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, shlex.join(command)],
        input=input_data,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )


def set_pi_keyboard_service(host: str, action: str) -> None:
    if action not in ('stop', 'start'):
        raise ValueError(f'Nieobsługiwana akcja systemd: {action!r}')
    ssh_command(host, ['sudo', '-n', 'systemctl', action, 'pi-keyboard.service'], timeout=SSH_TIMEOUT)


def wait_for_marker(process, marker: str, timeout: float, exact: bool = True, description: str = 'process'):
    messages = queue.Queue()

    def read_until_marker():
        lines = []
        assert process.stdout is not None
        for line in process.stdout:
            stripped = line.strip()
            matched = (stripped == marker) if exact else stripped.startswith(marker)
            if matched:
                messages.put(('ready', stripped))
                return
            lines.append(line)
            lines = lines[-50:]
        messages.put(('failed', ''.join(lines)))

    threading.Thread(target=read_until_marker, daemon=True).start()
    try:
        state, detail = messages.get(timeout=timeout)
    except queue.Empty as error:
        raise TimeoutError(f'{description} did not emit {marker!r} within {timeout}s.') from error
    if state != 'ready':
        raise RuntimeError(f'{description} exited before emitting {marker!r}: {detail}')
    return detail


def wait_ready(process, timeout):
    """Zachowane dla wstecznej kompatybilności z testami jednostkowymi."""
    return wait_for_marker(process, 'SERVER_READY', timeout, exact=True, description='Host verifier')


def _active_slices(config, args):
    users = list(config['target_user_ids'])
    phrases = list(config['phrases'])
    seeds = list(config['trial_seeds'])
    if getattr(args, 'max_users', None) is not None:
        users = users[:args.max_users]
    if getattr(args, 'max_phrases', None) is not None:
        phrases = phrases[:args.max_phrases]
    if getattr(args, 'max_seeds', None) is not None:
        seeds = seeds[:args.max_seeds]
    return users, phrases, seeds


def trial_matrix(config, args=None):
    users, phrases, seeds = _active_slices(config, args) if args is not None else (
        list(config['target_user_ids']),
        list(config['phrases']),
        list(config['trial_seeds']),
    )

    max_other_users = getattr(args, 'max_other_users', 0) if args is not None else 0
    
    for target_idx, target_user in enumerate(users):
        other_candidates = [
            users[(target_idx + offset) % len(users)]
            for offset in range(1, len(users))
        ]
        if max_other_users and max_other_users > 0:
            other_candidates = other_candidates[:max_other_users]

        for phrase_index, text in enumerate(phrases):
            yield {
                'trial_id': f'genuine_playback-u{target_user}-p{phrase_index}',
                'condition': 'genuine_playback',
                'target_user': target_user,
                'source_user': target_user,
                'phrase_index': phrase_index,
                'seed': 0,
                'text': text,
            }

            for seed in seeds:
                yield {
                    'trial_id': f'target_profile-u{target_user}-p{phrase_index}-s{seed}',
                    'condition': 'target_profile',
                    'target_user': target_user,
                    'source_user': target_user,
                    'phrase_index': phrase_index,
                    'seed': seed,
                    'text': text,
                }

                yield {
                    'trial_id': f'dumb_bot-u{target_user}-p{phrase_index}-s{seed}',
                    'condition': 'dumb_bot',
                    'target_user': target_user,
                    'source_user': 'bot',
                    'phrase_index': phrase_index,
                    'seed': seed,
                    'text': text,
                }

                for source_user in other_candidates:
                    yield {
                        'trial_id': f'other_user-u{target_user}-src{source_user}-p{phrase_index}-s{seed}',
                        'condition': 'other_user',
                        'target_user': target_user,
                        'source_user': source_user,
                        'phrase_index': phrase_index,
                        'seed': seed,
                        'text': text,
                    }

    # --- ETAP 3: Mechanizm obronny HitM-PUF ---
    if args is not None and args.with_hitm_defense:
        # Najpierw wariant ataku na profilach zamaskowanych (bez użycia ESP32/CDC-ACM)
        for delta in args.hitm_deltas:
            for target_user in users:
                for phrase_index, text in enumerate(phrases):
                    for seed in seeds:
                        yield {
                            'trial_id': f'target_profile_masked_{delta}ms-u{target_user}-p{phrase_index}-s{seed}',
                            'condition': f'target_profile_masked_{delta}ms',
                            'target_user': target_user,
                            'source_user': target_user,
                            'phrase_index': phrase_index,
                            'seed': seed,
                            'text': text,
                            'hitm_enabled': False,
                            'mask_delta_max_ms': int(delta),
                        }

        # Następnie zgrupowany blok prób HitM wymagających wyłącznego dostępu do /dev/ttyUSB0 i /dev/ttyGS0
        for delta in args.hitm_deltas:
            for target_user in users:
                for phrase_index, text in enumerate(phrases):
                    yield {
                        'trial_id': f'genuine_playback_hitm_{delta}ms-u{target_user}-p{phrase_index}',
                        'condition': f'genuine_playback_hitm_{delta}ms',
                        'target_user': target_user,
                        'source_user': target_user,
                        'phrase_index': phrase_index,
                        'seed': 0,
                        'text': text,
                        'hitm_enabled': True,
                        'hitm_delta_max_ms': int(delta),
                    }


def _validate_profile_provenance(profile_data, user, config):
    if profile_data['user_id'] != user:
        raise ValueError(f'Profile provenance mismatch for user {user}.')
    for key in ('model_sha256', 'model_metadata_sha256',
                'evaluation_data_sha256', 'evaluation_metadata_sha256'):
        if profile_data.get(key) != config[key]:
            raise ValueError(f'Profile artifact mismatch for user {user}: {key}.')


def create_artifacts(config, run_dir, args=None):
    profiles, centroids, raw_schedules, salts = {}, {}, {}, {}
    users, phrases, _ = _active_slices(config, args) if args is not None else (
        list(config['target_user_ids']),
        list(config['phrases']),
        list(config['trial_seeds']),
    )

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
        'flights_by_pair': {},
    }
    bot_path = run_dir / 'profile_bot.json'
    bot_path.write_text(json.dumps(bot_profile), encoding='utf-8')
    profiles['bot'] = bot_profile

    for user in users:
        profile_path = run_dir / f'profile_{user}.json'
        subprocess.run(
            [sys.executable, str(PROFILE_SCRIPT), '--user', str(user),
             '--model', config['model_path'], '--output', str(profile_path)],
            env=env,
            check=True,
            timeout=START_TIMEOUT,
        )
        profiles[user] = json.loads(profile_path.read_text(encoding='utf-8'))
        _validate_profile_provenance(profiles[user], user, config)

        if args is not None and args.with_hitm_defense:
            for delta in args.hitm_deltas:
                masked_key = f'{user}_masked_{delta}ms'
                masked_path = run_dir / f'profile_{masked_key}.json'
                subprocess.run(
                    [sys.executable, str(PROFILE_SCRIPT), '--user', str(user),
                     '--model', config['model_path'], '--mask-delta-max-ms', str(delta),
                     '--output', str(masked_path)],
                    env=env,
                    check=True,
                    timeout=START_TIMEOUT,
                )
                profiles[masked_key] = json.loads(masked_path.read_text(encoding='utf-8'))
                _validate_profile_provenance(profiles[masked_key], user, config)

        salt = secrets.token_hex(32)
        salts[user] = salt

        centroid_path = run_dir / f'centroid_{user}.npy'
        subprocess.run(
            [sys.executable, str(CENTROID_SCRIPT), '--user', str(user),
             '--model', config['model_path'], '--output', str(centroid_path),
             '--salt', salt],
            env=env,
            check=True,
            timeout=START_TIMEOUT,
        )
        if not centroid_path.is_file():
            raise FileNotFoundError(
                f'Centroid generator {CENTROID_SCRIPT} exited successfully but did not create '
                f'{centroid_path} for user {user}.'
            )
        centroids[user] = centroid_path

        for phrase_idx, text in enumerate(phrases):
            try:
                raw_events = extract_raw_schedule(user, config['max_section_len'], phrase_idx)
                raw_path = run_dir / f'raw_schedule_u{user}_p{phrase_idx}.json'
                raw_path.write_text(json.dumps(raw_events), encoding='utf-8')
                raw_schedules[(user, text)] = raw_path
            except ValueError as error:
                print(f"[!] {error}")

    save_json(run_dir / 'user_salts.json', {str(u): s for u, s in salts.items()})
    return profiles, centroids, raw_schedules, salts


def upload_artifacts(args, run_dir, profiles, raw_schedules):
    paths = [run_dir / f'profile_{key}.json' for key in profiles]
    paths.extend(raw_schedules.values())
    payload = {path.name: path.read_text(encoding='utf-8') for path in paths}
    remote_dir = str(PurePosixPath(args.pi_data_dir) / run_dir.name)
    ssh_command(args.pi_ssh, ['python3', '-c', REMOTE_UPLOAD, remote_dir], input_data=json.dumps(payload))
    return remote_dir


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass


def execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids, raw_schedules, salts):
    user, source, seed = trial['target_user'], trial['source_user'], trial['seed']
    user_salt = salts[user]
    max_len = config['max_section_len']
    is_hitm = bool(trial.get('hitm_enabled', False))
    mask_delta = trial.get('mask_delta_max_ms')
    is_playback = trial['condition'] == 'genuine_playback' or trial['condition'].startswith('genuine_playback_hitm_')

    if is_playback:
        raw_path = raw_schedules.get((source, trial['text']))
        if not raw_path:
            raise ValueError("Brak fizycznego odtworzenia dla tej frazy w bazie Aalto.")
        events = json.loads(raw_path.read_text(encoding='utf-8'))
        profile_key = None
    else:
        profile_key = f'{source}_masked_{mask_delta}ms' if mask_delta is not None else source
        events = schedule.generate(trial['text'], profiles[profile_key], seed, 'empirical')

    expected_keys = [event['key'] for event in events[:max_len]]
    result_path = run_dir / f'{trial["trial_id"]}.json'
    receiver_trace = run_dir / f'{trial["trial_id"]}_receiver.json'
    sender_trace = run_dir / f'{trial["trial_id"]}_sender.json'
    evaluation_output = run_dir / f'{trial["trial_id"]}_evaluation.json'

    command = [
        sys.executable, '-u', str(VERIFIER_SCRIPT),
        '--user', str(user),
        '--centroid', str(centroids[user]),
        '--trial-id', trial['trial_id'],
        '--config', str(args.config),
        '--model', config['model_path'],
        '--result', str(result_path),
        '--expected-keys-stdin',
        '--trace', str(receiver_trace),
        '--salt', user_salt,
    ]
    if is_hitm:
        command.extend([
            '--hitm-enabled',
            '--delta-max-ms', str(trial['hitm_delta_max_ms']),
            '--device-id', args.hitm_device_id,
            '--control-port', str(args.hitm_control_port),
        ])

    remote_command = [
        'timeout', '--signal=TERM', '--kill-after=5', str(TRIAL_TIMEOUT - 15),
        'python3', '-u', args.pi_script,
        '--seed', str(seed),
        '--trial-id', trial['trial_id'],
        '--host', args.host_ip,
        '--text', trial['text'],
        '--max-len', str(max_len),
        '--trace', str(PurePosixPath(remote_dir) / f'{trial["trial_id"]}_sender.json'),
    ]
    if is_playback:
        raw_name = f'raw_schedule_u{source}_p{trial["phrase_index"]}.json'
        remote_command.extend(['--raw-schedule', str(PurePosixPath(remote_dir) / raw_name)])
    else:
        remote_input = str(PurePosixPath(remote_dir) / f'profile_{profile_key}.json')
        remote_command.extend(['--profile', remote_input])

    if is_hitm:
        remote_command.extend([
            '--hitm-enabled',
            '--esp32-uart', args.hitm_esp32_uart,
            '--cdc-path', args.hitm_cdc_path,
        ])

    verifier_proc = subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pi_proc = None
    relay_proc = None
    relay_log_file = None

    try:
        assert verifier_proc.stdin is not None
        verifier_proc.stdin.write(json.dumps(expected_keys))
        verifier_proc.stdin.close()

        if is_hitm:
            # 1. Czekamy na otwarcie kanału sterującego TCP po stronie serwera
            wait_for_marker(
                verifier_proc,
                'HITM_CONTROL_READY:',
                START_TIMEOUT,
                exact=False,
                description='HitM host verifier',
            )

            # 2. Uruchamiamy emulator na Raspberry Pi w trybie --hitm-enabled i czekamy na gotowość CDC-ACM
            ssh_argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', args.pi_ssh, shlex.join(remote_command)]
            pi_proc = subprocess.Popen(
                ssh_argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            wait_for_marker(
                pi_proc,
                'HITM_CDC_READY',
                min(START_TIMEOUT, 30),
                exact=True,
                description='Raspberry Pi HitM sender',
            )

            # 3. Uruchamiamy w tle blind_relay_client.py, który realizuje HANDSHAKE + RESYNC
            relay_cmd = [
                sys.executable, '-u', str(BLIND_RELAY_SCRIPT),
                '--server-host', '127.0.0.1',
                '--control-port', str(args.hitm_control_port),
            ]
            if args.hitm_com_port:
                relay_cmd.extend(['--com-port', args.hitm_com_port])
            relay_log_path = run_dir / f'{trial["trial_id"]}_relay.log'
            relay_log_file = relay_log_path.open('w', encoding='utf-8')
            relay_proc = subprocess.Popen(
                relay_cmd,
                env=env,
                stdout=relay_log_file,
                stderr=subprocess.STDOUT,
            )

            pi_output, _ = pi_proc.communicate(timeout=TRIAL_TIMEOUT)
            if pi_proc.returncode:
                raise RuntimeError(f'Raspberry Pi HitM sender exited {pi_proc.returncode}: {pi_output}')

            output, _ = verifier_proc.communicate(timeout=TRIAL_TIMEOUT)
            if verifier_proc.returncode:
                raise RuntimeError(f'Verifier exited {verifier_proc.returncode}: {output}')
        else:
            wait_ready(verifier_proc, START_TIMEOUT)
            ssh_command(args.pi_ssh, remote_command, timeout=TRIAL_TIMEOUT)
            output, _ = verifier_proc.communicate(timeout=TRIAL_TIMEOUT)
            if verifier_proc.returncode:
                raise RuntimeError(f'Verifier exited {verifier_proc.returncode}: {output}')

        result = json.loads(result_path.read_text(encoding='utf-8'))

        sender_filename = f"{trial['trial_id']}_sender.json"
        remote_trace_path = f"{args.pi_ssh}:{str(PurePosixPath(remote_dir) / sender_filename)}"
        subprocess.run(
            ['scp', '-o', 'BatchMode=yes', remote_trace_path, str(sender_trace)],
            check=True,
            timeout=15,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        subprocess.run(
            [sys.executable, str(EVALUATE_ONLINE_SCRIPT),
             '--sender', str(sender_trace),
             '--receiver', str(receiver_trace),
             '--config', str(args.config),
             '--model', config['model_path'],
             '--centroid', str(centroids[user]),
             '--salt', user_salt,
             '--output', str(evaluation_output)],
            env=env,
            check=True,
        )

        online_eval = json.loads(evaluation_output.read_text(encoding='utf-8'))
        result['score_delta'] = online_eval['score_delta']
        return result

    finally:
        _terminate_process(relay_proc)
        _terminate_process(pi_proc)
        _terminate_process(verifier_proc)
        if relay_log_file is not None:
            try:
                relay_log_file.close()
            except Exception:
                pass


def summarize(records, planned, threshold):
    conditions = {}
    for record in records:
        group = conditions.setdefault(record['condition'], {'completed': 0, 'failed': 0, 'above_reference': 0})
        if record['status'] == 'completed':
            group['completed'] += 1
            group['above_reference'] += int(record['score'] >= threshold)
            if record.get('masked_score') is not None:
                group['masked_above_reference'] = group.get('masked_above_reference', 0) + int(
                    record['masked_score'] >= threshold
                )
        else:
            group['failed'] += 1
    return {
        'planned': planned,
        'recorded': len(records),
        'unattempted': planned - len(records),
        'conditions': conditions,
        'threshold': threshold,
        'threshold_note': 'Exploratory offline threshold; not hardware-calibrated or genuine-user accuracy.',
    }


def append_record(path, record):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, 'a', encoding='utf-8') as file:
        file.write(json.dumps(record, allow_nan=False) + '\n')


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run online Raspberry Pi verification trials from Windows (Etap 2 & Etap 3).')
    parser.add_argument('--config', type=Path, required=True, help='Path to the attack manifest.')
    parser.add_argument('--pi-ssh', required=True, help='Preconfigured SSH user and hostname.')
    parser.add_argument('--pi-script', required=True, help='Absolute POSIX path to send_usb_keystrokes.py on the Pi.')
    parser.add_argument('--pi-data-dir', help='Private Pi directory (default: spoofing-private beside the Pi repository).')
    parser.add_argument('--host-ip', required=True, help='Windows IPv4 address reachable from the Pi.')
    parser.add_argument('--max-trials', type=int, help='Run only the first N trials for a pilot.')

    # Parametry redukcji macierzy (np. do smoke testu obejmującego Etap 2 + Etap 3)
    parser.add_argument('--max-users', type=int, default=None, help='Ogranicz liczbę testowanych ofiar (>=2).')
    parser.add_argument('--max-phrases', type=int, default=None, help='Ogranicz liczbę testowanych fraz (>=1).')
    parser.add_argument('--max-seeds', type=int, default=None, help='Ogranicz liczbę powtórzeń/ziaren (>=1).')

    # Parametry mechanizmu obronnego Etapu 3 (HitM-PUF)
    parser.add_argument('--with-hitm-defense', action='store_true',
                        help='Dołącz testy obrony Etapu 3 (HitM-PUF: genuine_playback_hitm_* i target_profile_masked_*).')
    parser.add_argument('--hitm-deltas', type=int, nargs='+', default=[30, 45, 60],
                        help='Seria amplitud maski FIFO delta_max [ms] (domyślnie: 30 45 60).')
    parser.add_argument('--hitm-device-id', type=str, default='esp32-hitm-01',
                        help="Identyfikator zarejestrowanego urządzenia ESP32 PUF (domyślnie: 'esp32-hitm-01').")
    parser.add_argument('--hitm-control-port', type=int, default=DEFAULT_CONTROL_PORT,
                        help=f'Port TCP kanału sterującego HitM (domyślnie: {DEFAULT_CONTROL_PORT}).')
    parser.add_argument('--hitm-com-port', type=str, default=None,
                        help='Opcjonalny jawny port COM dla blind_relay_client.py (domyślnie autodetekcja).')
    parser.add_argument('--hitm-esp32-uart', type=str, default='/dev/ttyUSB0',
                        help='Port UART ESP32 na Raspberry Pi (domyślnie: /dev/ttyUSB0).')
    parser.add_argument('--hitm-cdc-path', type=str, default='/dev/ttyGS0',
                        help='Ścieżka USB CDC-ACM na Raspberry Pi (domyślnie: /dev/ttyGS0).')
    parser.add_argument(
        '--max-other-users',
        type=int,
        default=2,
        help='Liczba innych użytkowników (impostorów) na ofiarę w wariancie other_user (domyślnie: 2; 0 = każdy z każdym).',
    )

    args = parser.parse_args()

    if args.pi_data_dir is None:
        repo_root = PurePosixPath(args.pi_script).parent.parent.parent
        args.pi_data_dir = str(repo_root.parent / 'spoofing-private')
    if not PurePosixPath(args.pi_script).is_absolute() or not PurePosixPath(args.pi_data_dir).is_absolute():
        parser.error('Pi paths must be absolute POSIX paths.')
    if args.max_trials is not None and args.max_trials <= 0:
        parser.error('--max-trials must be positive.')
    if args.max_users is not None and args.max_users < 2:
        parser.error('--max-users must be at least 2 (required for other_user cross-trials).')
    if args.max_phrases is not None and args.max_phrases <= 0:
        parser.error('--max-phrases must be positive.')
    if args.max_seeds is not None and args.max_seeds <= 0:
        parser.error('--max-seeds must be positive.')
    if args.with_hitm_defense:
        if not args.hitm_deltas or any(d <= 0 or d > MAX_DELTA_MS_CAP for d in args.hitm_deltas):
            parser.error(f'--hitm-deltas values must be integers in [1, {MAX_DELTA_MS_CAP}].')
        # Deduplikacja przy zachowaniu kolejności
        args.hitm_deltas = list(dict.fromkeys(args.hitm_deltas))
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
        profiles, centroids, raw_schedules, salts = create_artifacts(config, run_dir, args=args)
        remote_dir = upload_artifacts(args, run_dir, profiles, raw_schedules)
        return run_dir, remote_dir, profiles, centroids, raw_schedules, salts
    except (Exception, KeyboardInterrupt) as error:
        detail = {'stage': 'setup', 'error': str(error)}
        save_json(run_dir / 'setup_failure.json', detail)
        raise


def run_all_trials(args, config, run_dir, remote_dir, profiles, centroids, raw_schedules, salts):
    threshold = config['calibration_threshold']
    trials = list(trial_matrix(config, args=args))
    if args.max_trials is not None:
        trials = trials[:args.max_trials]

    total_trials = len(trials)
    manifest = {
        'config': config,
        'run_id': run_dir.name,
        'remote_dir': remote_dir,
        'planned_trials': total_trials,
        'threshold': threshold,
        'hitm_defense_enabled': bool(args.with_hitm_defense),
        'hitm_deltas_ms': list(args.hitm_deltas) if args.with_hitm_defense else [],
        'hitm_device_id': args.hitm_device_id if args.with_hitm_defense else None,
    }
    save_json(run_dir / 'manifest.json', manifest)

    records = []
    pi_service_stopped = False

    try:
        for index, trial in enumerate(trials, start=1):
            if trial.get('hitm_enabled') and not pi_service_stopped:
                print('\n[*] Zatrzymywanie usługi pi-keyboard.service na Raspberry Pi przed próbami HitM...', flush=True)
                set_pi_keyboard_service(args.pi_ssh, 'stop')
                pi_service_stopped = True
                # Chwila na zwolnienie deskryptorów /dev/ttyUSB0 i /dev/ttyGS0 przez jądro Linux
                time.sleep(1.0)

            record = {key: value for key, value in trial.items() if key != 'text'}
            try:
                result = execute_trial(args, config, run_dir, remote_dir, trial, profiles, centroids, raw_schedules, salts)
                record.update({
                    'status': 'completed',
                    'score': result['score'],
                    'event_count': result['event_count'],
                    'score_delta': result.get('score_delta'),
                })
                if 'masked_score' in result:
                    record['masked_score'] = result['masked_score']
                if 'hitm_unmask_stats' in result:
                    record['hitm_unmask_stats'] = result['hitm_unmask_stats']
            except Exception as error:
                record.update({'status': 'failed', 'error': str(error)})
            records.append(record)
            append_record(run_dir / 'trials.jsonl', record)

            percent = (index / total_trials) * 100
            if 'score' in record:
                extra = f" | masked={record['masked_score']:.6f}" if 'masked_score' in record else ''
                score_display = f"{record['score']:.6f}{extra}"
            else:
                score_display = f"FAILED ({record.get('error', '')})"
            print(f"\n[{index}/{total_trials} | {percent:.1f}%] {record['trial_id']}: {score_display}", flush=True)
    finally:
        if pi_service_stopped:
            try:
                print('\n[*] Wznawianie usługi pi-keyboard.service na Raspberry Pi...', flush=True)
                set_pi_keyboard_service(args.pi_ssh, 'start')
            except Exception as svc_error:
                print(
                    f'[!] UWAGA: Nie udało się wznowić usługi pi-keyboard.service na {args.pi_ssh}: {svc_error}',
                    file=sys.stderr,
                    flush=True,
                )
        save_json(run_dir / 'summary.json', summarize(records, len(trials), threshold))


def main():
    args = parse_arguments()
    config = validate_config(json.loads(args.config.read_text(encoding='utf-8')))
    run_dir, remote_dir, profiles, centroids, raw_schedules, salts = setup_run_environment(args, config)
    run_all_trials(args, config, run_dir, remote_dir, profiles, centroids, raw_schedules, salts)


if __name__ == '__main__':
    main()