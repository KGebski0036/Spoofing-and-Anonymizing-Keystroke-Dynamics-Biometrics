import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from settings import *

# Podpięcie skryptów malinki do wygenerowania harmonogramu offline
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / ATTACK_PI_SITE_DIR))
import experiment_schedule as schedule

def load_data():
    meta = joblib.load(META_PATH)
    with np.load(EVALUATION_DATA_PATH) as data:
        timing, keys, users = (data[name].copy() for name in ('timing', 'keys', 'user'))
    mean, std = np.asarray(meta['mean']), np.asarray(meta['std'])
    return timing, keys, users, mean, std


def enrollment_rows(users, user):
    rows = np.flatnonzero(users == user)
    if len(rows) <= ENROLLMENT_SIZE:
        raise ValueError(f'User {user} needs more than {ENROLLMENT_SIZE} sections.')
    return rows[:ENROLLMENT_SIZE], rows[ENROLLMENT_SIZE:]


def verifier_module():
    spec = importlib.util.spec_from_file_location('experiment_verifier', VERIFIER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError('Cannot summarize an empty set.')
    rng = np.random.default_rng(42)
    bootstrap_medians = np.median(rng.choice(values, size=(1000, len(values)), replace=True), axis=1)
    return {
        'count': len(values), 'min': float(np.min(values)),
        'p05': float(np.percentile(values, 5)), 'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)), 'max': float(np.max(values)),
        'median_bootstrap_95': np.percentile(bootstrap_medians, [2.5, 97.5]).tolist()
    }


def embed(model, timing, keys):
    result = model({'timing': timing, 'keys': keys.astype(np.int32)}, training=False).numpy()
    norms = np.linalg.norm(result, axis=1)
    if result.ndim != 2 or result.shape[1] != 128 or np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError('Encoder returned invalid embeddings.')
    return result / norms[:, None], result


def make_centroid(raw):
    center = raw.mean(axis=0)
    norm = np.linalg.norm(center)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Invalid centroid.')
    return center / norm


def evaluate(profile_path, text, trials):
    if trials <= 0:
        raise ValueError('Trials must be positive.')
    
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    timing, keys, users, mean, std = load_data()
    enrollment, target_probe = enrollment_rows(users, 0)
    
    if profile['user_id'] != 0 or profile['enrollment_rows'] != enrollment.tolist():
        raise ValueError('Profile does not match target enrollment; refusing possible data leakage.')
        
    verifier = verifier_module()
    model = tf.keras.models.load_model(ENCODER_PATH)
    unit, raw = embed(model, timing, keys)
    center = make_centroid(raw[enrollment])
    
    eligible = [int(u) for u in np.unique(users) if u != 0 and np.count_nonzero(users == u) > ENROLLMENT_SIZE]
    calibration, test_users = np.array_split(eligible, 2)
    cal_centers, cal_probe = [], []
    
    for user in calibration:
        enroll, probe = enrollment_rows(users, user)
        cal_centers.append(make_centroid(raw[enroll]))
        cal_probe.append(unit[probe])
        
    genuine = np.concatenate([probes @ cal_centers[i] for i, probes in enumerate(cal_probe)])
    impostor = np.concatenate([probes @ cal_centers[(i + 1) % len(cal_centers)] for i, probes in enumerate(cal_probe)])
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    errors = [(abs(np.mean(impostor >= t) - np.mean(genuine < t)), float(t)) for t in thresholds]
    threshold = min(errors)[1]
    
    target_genuine = unit[target_probe] @ center
    impostor_rows = np.concatenate([enrollment_rows(users, user)[1] for user in test_users])
    target_impostor = unit[impostor_rows] @ center
    
    modes = {}
    for mode in ('baseline', 'empirical'):
        values = []
        for seed in range(trials):
            events = schedule.generate(text, profile, seed, mode)
            tuples = [(event['press_ms'] / 1000, event['release_ms'] / 1000, event['key']) for event in events]
            x, k = verifier.prepare_input(tuples, mean, std)
            vector, _ = embed(model, x, k)
            values.append(float(vector[0] @ center))
        modes[mode] = {
            **summary(values), 'scores': values,
            'accepted_count': int(np.count_nonzero(np.asarray(values) >= threshold)),
            'accepted_fraction': float(np.mean(np.asarray(values) >= threshold))
        }
        
    return {
        'target_user': 0, 'enrollment_rows': enrollment.tolist(),
        'calibration_threshold': threshold,
        'target_false_reject_rate': float(np.mean(target_genuine < threshold)),
        'target_false_accept_rate': float(np.mean(target_impostor >= threshold)),
        'seeds': list(range(trials)), 'synthetic': modes,
    }


def save_json(path, value):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description='Evaluate a generated profile offline against the model.')
    parser.add_argument('--profile', type=Path, required=True, help='Path to the user profile JSON.')
    parser.add_argument('--text', required=True, help='Phrase to type.')
    parser.add_argument('--trials', type=int, default=20, help='Number of generation attempts.')
    parser.add_argument('--output', type=Path, help='Where to save the evaluation results.')
    args = parser.parse_args()

    result = evaluate(args.profile, args.text, args.trials)
    
    if args.output:
        save_json(args.output, result)
        print(f'Evaluation saved to {args.output}')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()