import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic.model_metadata import file_sha256, load_evaluation_data, model_metadata_path


def load_data(model_path):
    timing, keys, users, mean, std = load_evaluation_data(EVALUATION_DATA_PATH, META_PATH, model_path)
    
    if users.shape != (len(timing),) or mean.shape != (3,) or std.shape != (3,):
        raise ValueError('User labels or scaler dimensions do not match.')
    if not np.isfinite(timing).all() or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Dataset or scaler contains invalid values.')
    if np.any(keys < 0) or np.any(keys > 255) or not np.issubdtype(keys.dtype, np.integer):
        raise ValueError('Dataset key IDs are invalid.')
        
    return timing, keys, users, mean, std


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def enrollment_rows(users, user):
    rows = np.flatnonzero(users == user)
    if len(rows) <= ENROLLMENT_SIZE:
        raise ValueError(f'User {user} needs more than {ENROLLMENT_SIZE} sections.')
    return rows[:ENROLLMENT_SIZE], rows[ENROLLMENT_SIZE:]


def build_profile(user, model_path):
    timing, keys, users, mean, std = load_data(model_path)
    _, attacker_rows = enrollment_rows(users, user)
    
    holds, flights, holds_by_key, flights_by_pair = [], [], {}, {}
    
    for row in attacker_rows:
        count = np.count_nonzero(keys[row])
        raw = np.expm1(timing[row, :count] * std + mean)
        for index in range(count):
            hold = float(raw[index, 0])
            if hold > 0:
                holds.append(hold)
                holds_by_key.setdefault(str(int(keys[row, index])), []).append(hold)
            if index:
                flight = float(raw[index, 1] - 500)
                flights.append(flight)
                pair = f'{int(keys[row, index - 1])},{int(keys[row, index])}'
                flights_by_pair.setdefault(pair, []).append(flight)
                
    if not holds or not flights:
        raise ValueError('Insufficient enrollment timings to build a profile.')
        
    log_hold = np.log1p(holds)
    log_flight = np.log1p(np.asarray(flights) + 500)
    
    return {
        'user_id': int(user), 
        'profile_rows': attacker_rows.tolist(),
        'model_sha256': file_sha256(model_path),
        'model_metadata_sha256': file_sha256(model_metadata_path(model_path)),
        'evaluation_data_sha256': file_sha256(EVALUATION_DATA_PATH),
        'evaluation_metadata_sha256': file_sha256(META_PATH),
        'mu_hold': float(np.mean(log_hold)), 
        'sigma_hold': float(np.std(log_hold)),
        'mu_flight': float(np.mean(log_flight)), 
        'sigma_flight': float(np.std(log_flight)),
        'holds': holds, 
        'flights': flights, 
        'holds_by_key': holds_by_key,
        'flights_by_pair': flights_by_pair,
    }


def main():
    parser = argparse.ArgumentParser(description='Extract hardware spoofing profile from dataset.')
    parser.add_argument('--output', type=Path, required=True, help='Path to save the generated JSON profile.')
    parser.add_argument('--user', type=int, default=0, help='Target user ID to profile.')
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()

    save_json(args.output, build_profile(args.user, args.model))
    print(f'Profile for user {args.user} saved to {args.output}')


if __name__ == '__main__':
    main()