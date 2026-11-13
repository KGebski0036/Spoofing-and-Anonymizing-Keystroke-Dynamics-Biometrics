import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SHARED_LOGIC_DIR = PROJECT_ROOT / 'shared_logic'
sys.path.insert(0, str(SHARED_LOGIC_DIR))

from settings import *
import experiment_schedule as schedule
import hid_keyboard as simulator


def save_trace(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def transitions(events):
    boundaries = []
    for index, event in enumerate(schedule.validate_events(events)):
        boundaries.append((event['press_ms'], 1, index, event['key']))
        boundaries.append((event['release_ms'], 0, index, event['key']))
    return sorted(boundaries)


def send_schedule(device, events, clock=time.monotonic, sleep=time.sleep):
    held = set()
    writes = []
    start = clock()
    try:
        for offset, press, _, key in transitions(events):
            remaining = start + offset / 1000 - clock()
            if remaining > 0:
                sleep(remaining)
                
            if press:
                held.add(key)
            else:
                held.remove(key)
                
            hid_keys = sorted(simulator.key_report(schedule.key_character(code))[2] for code in held)
            report = bytes([0, 0] + hid_keys + [0] * (6 - len(hid_keys)))
            
            before = clock()
            simulator.write_report(device, report)
            after = clock()
            
            writes.append({'key': key, 'action': 'press' if press else 'release',
                           'planned_ms': offset, 'before_ms': (before - start) * 1000,
                           'after_ms': (after - start) * 1000})
    finally:
        simulator.write_report(device, EMPTY_REPORT)
        
    return writes


def main():
    def interrupt_on_termination(signum, frame):
        raise SystemExit(f'Terminated by signal {signum}')

    signal.signal(signal.SIGTERM, interrupt_on_termination)
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, interrupt_on_termination)
        
    parser = argparse.ArgumentParser(description='Simulate empirical typing dynamics over USB HID.')
    parser.add_argument('--profile', type=Path, help='Path to statistical profile.')
    parser.add_argument('--raw-schedule', type=Path, help='Path to raw JSON playback schedule.')
    parser.add_argument('--text', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trial-id', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--max-len', type=int, required=True, help='Limit długości wstrzykiwanej sekwencji.')
    parser.add_argument('--trace', type=Path, help='Opt-in sensitive trace; must not already exist.')
    args = parser.parse_args()
    
    if args.trace and args.trace.exists():
        raise FileExistsError(f'Trace already exists: {args.trace}')
        
    if args.raw_schedule:
        events = json.loads(args.raw_schedule.read_text(encoding='utf-8'))
        events = events[:args.max_len]
        payload = {'trial_id': args.trial_id, 'mode': 'playback', 'events': events}
    elif args.profile:
        source = json.loads(args.profile.read_text(encoding='utf-8'))
        events = schedule.generate(args.text, source, args.seed, 'empirical')
        events = events[:args.max_len]
        payload = {'trial_id': args.trial_id, 'mode': 'empirical', 'seed': args.seed, 'events': events}
    else:
        parser.error("Należy podać albo --profile, albo --raw-schedule.")

    with HID_PATH.open('wb', buffering=0) as device:
        with socket.create_connection((args.host, HOST_PORT), timeout=SOCKET_TIMEOUT) as connection:
            connection.sendall(b'START_TEST')
            simulator.wait_for_ack(connection)
            
            payload['writes'] = send_schedule(device, events)
            
            connection.sendall(b'END_TEST')
            
    if args.trace:
        save_trace(args.trace, payload)
        
    print(f"TRIAL {args.trial_id}: seed={args.seed} keys={len(events)} "
          f"writes={len(payload['writes'])}")


if __name__ == '__main__':
    main()