import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *

from shared_logic import experiment_schedule as schedule
from shared_logic.model_metadata import file_sha256, load_evaluation_data, model_metadata_path
from shared_logic.template_protection import protect_embedding

def load_data(model_path):
    return load_evaluation_data(EVALUATION_DATA_PATH, META_PATH, model_path)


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
        'count': len(values),
        'min': float(np.min(values)),
        'p05': float(np.percentile(values, 5)),
        'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)),
        'max': float(np.max(values)),
        'median_bootstrap_95': np.percentile(bootstrap_medians, [2.5, 97.5]).tolist(),
    }


def embed(model, timing, keys, embedding_dim=None):
    result = model({'timing': timing, 'keys': keys.astype(np.int32)}, training=False).numpy()
    norms = np.linalg.norm(result, axis=1)
    expected_dim = embedding_dim or model.output_shape[-1]
    if result.ndim != 2 or result.shape[1] != expected_dim or np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError(f'Encoder returned invalid embeddings (expected [N, {expected_dim}], got {result.shape}).')
    return result / norms[:, None], result


def make_centroid(raw):
    center = raw.mean(axis=0)
    norm = np.linalg.norm(center)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Invalid centroid.')
    return center / norm


def evaluate(profile_path, text, trials, target_user=None, *, config_path, model_path, salt=None):
    if trials <= 0:
        raise ValueError('Trials must be positive.')

    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    
    # Jesli nie podano jawnie --user, pobieramy tozsamosc bezposrednio z profilu
    profile_user = int(profile['user_id'])
    if target_user is None:
        target_user = profile_user
    elif target_user != profile_user:
        raise ValueError(
            f'Target user mismatch: CLI specified user {target_user}, '
            f'but profile was generated for user {profile_user}.'
        )

    timing, keys, users, mean, std = load_data(model_path)
    enrollment, target_probe = enrollment_rows(users, target_user)

    if profile['enrollment_rows'] != enrollment.tolist():
        raise ValueError('Profile does not match target enrollment; refusing possible data leakage.')

    verifier = verifier_module()
    model = tf.keras.models.load_model(model_path)

    embedding_dim, max_section_len = verifier.load_model_metadata(model, config_path, model_path)
    if timing.shape[1] != max_section_len:
        raise ValueError('Evaluation data length does not match model configuration.')

    unit, raw = embed(model, timing, keys, embedding_dim=embedding_dim)
    center = protect_embedding(make_centroid(raw[enrollment]), salt)

    target_config_path = Path(config_path)
    
    if not target_config_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono manifestu ataku offline: {target_config_path}")
        
    attack_config = json.loads(target_config_path.read_text(encoding='utf-8'))
    
    for path, key in (
        (model_path, 'model_sha256'),
        (model_metadata_path(model_path), 'model_metadata_sha256'),
        (EVALUATION_DATA_PATH, 'evaluation_data_sha256'),
        (META_PATH, 'evaluation_metadata_sha256'),
    ):
        if file_sha256(path) != attack_config[key]:
            raise ValueError(f'Artifact {path} does not match the attack manifest ({key}).')
        if profile.get(key) != attack_config[key]:
            raise ValueError(f'Profile does not match the attack manifest ({key}).')
    calibration = attack_config['calibration_user_ids']
    
    if target_user in calibration:
        raise ValueError("Krytyczny błąd: Ofiara znajduje się w grupie kalibracyjnej!")

    eligible = [
        int(u) for u in np.unique(users) 
        if u != target_user and np.count_nonzero(users == u) > ENROLLMENT_SIZE
    ]
    test_users = [u for u in eligible if u not in calibration]
    
    cal_centers, cal_probe = [], []

    for user in calibration:
        enroll, probe = enrollment_rows(users, user)
        cal_centers.append(make_centroid(raw[enroll]))
        cal_probe.append(unit[probe])

    genuine = np.concatenate([probes @ cal_centers[i] for i, probes in enumerate(cal_probe)])
    impostor = np.concatenate([
        probes @ cal_centers[j] 
        for i, probes in enumerate(cal_probe) 
        for j in range(len(cal_centers)) 
        if i != j
    ])
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    errors = [(abs(np.mean(impostor >= t) - np.mean(genuine < t)), float(t)) for t in thresholds]
    threshold = min(errors)[1]

    target_genuine = protect_embedding(unit[target_probe], salt) @ center
    impostor_rows = np.concatenate([enrollment_rows(users, user)[1] for user in test_users])
    target_impostor = protect_embedding(unit[impostor_rows], salt) @ center

    modes = {}
    for mode in ('baseline', 'empirical'):
        values = []
        for seed in range(trials):
            events = schedule.generate(text, profile, seed, mode)
            tuples = [(event['press_ms'] / 1000, event['release_ms'] / 1000, event['key']) for event in events]
            
            if 'max_section_len' in verifier.prepare_input.__code__.co_varnames:
                x, k = verifier.prepare_input(tuples, mean, std, max_section_len=max_section_len)
            else:
                x, k = verifier.prepare_input(tuples, mean, std)

            vector, _ = embed(model, x, k, embedding_dim=embedding_dim)
            protected = protect_embedding(vector[0], salt)
            values.append(float(protected @ center))

        modes[mode] = {
            **summary(values),
            'scores': values,
            'accepted_count': int(np.count_nonzero(np.asarray(values) >= threshold)),
            'accepted_fraction': float(np.mean(np.asarray(values) >= threshold)),
        }

    return {
        'target_user': target_user,
        'enrollment_rows': enrollment.tolist(),
        'calibration_threshold': threshold,
        'target_false_reject_rate': float(np.mean(target_genuine < threshold)),
        'target_false_accept_rate': float(np.mean(target_impostor >= threshold)),
        'seeds': list(range(trials)),
        'synthetic': modes,
    }


def save_json(path, value):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate a generated profile offline against the model.')
    parser.add_argument('--profile', type=Path, required=True, help='Path to the user profile JSON.')
    parser.add_argument('--text', required=True, help='Phrase to type.')
    parser.add_argument('--trials', type=int, default=20, help='Number of generation attempts.')
    parser.add_argument('--user', type=int, default=None, help='Target user ID (if omitted, extracted from profile).')
    parser.add_argument('--config', type=Path, required=True, help='Path to the attack manifest.')
    parser.add_argument('--model', type=Path, required=True, help='Path to trained encoder Keras model.')
    parser.add_argument('--output', type=Path, help='Where to save the evaluation results.')
    parser.add_argument('--salt', type=str, default=None,
                        help='Optional per-user secret salt for orthogonal template protection.')
    return parser.parse_args()


def main():
    args = parse_arguments()
    result = evaluate(
        args.profile,
        args.text,
        args.trials,
        target_user=args.user,
        config_path=args.config,
        model_path=args.model,
        salt=args.salt,
    )

    if args.output:
        save_json(args.output, result)
        print(f'Evaluation saved to {args.output}')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()