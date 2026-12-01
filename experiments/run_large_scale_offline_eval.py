#!/usr/bin/env python3
"""Large-scale offline evaluation for unseen users across a dense mask-delay grid.

The evaluation isolates threshold calibration from testing, uses real zero-effort
captures, and compares adaptive and non-adaptive attack profiles.
"""

import argparse
import csv
import glob
import hashlib
import math
import os
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from config import *
from shared_logic import MaskedPooling, timing_features
from shared_logic.biometrics.metrics import compute_eer, clustered_bootstrap_ci
from shared_logic import experiment_schedule as schedule
from shared_logic.protocol.hitm_protocol import compute_mask_delay_sec
from shared_logic.biometrics.model_metadata import (
    load_model_metadata,
    model_sequence_length,
    scaler,
)

COLUMNS = ['TEST_SECTION_ID', 'KEYSTROKE_ID', 'PRESS_TIME', 'RELEASE_TIME', 'KEYCODE']
DEFAULT_PHRASE = (
    'the quick brown fox jumps over the lazy dog while typing naturally '
    'with steady rhythm across the standard keyboard layout'
)


def participant_id(path: str) -> str:
    return os.path.basename(path).split('_')[0]


def read_raw_sections(path: str, min_keystrokes: int = MIN_SECTION_KEYSTROKES) -> list[dict]:
    """Load raw press, release, and key sections without truncation."""
    try:
        df = pd.read_csv(
            path,
            sep='\t',
            usecols=COLUMNS,
            encoding='latin-1',
            quoting=csv.QUOTE_NONE,
            on_bad_lines='skip',
        )
    except (OSError, ValueError, pd.errors.ParserError):
        return []

    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    sections = []
    for _, sec in df.groupby('TEST_SECTION_ID', sort=False):
        if len(sec) < min_keystrokes:
            continue
        sec = sec.sort_values(['PRESS_TIME', 'KEYSTROKE_ID'])
        press = sec['PRESS_TIME'].to_numpy(dtype=np.float64)
        release = sec['RELEASE_TIME'].to_numpy(dtype=np.float64)
        keys = (np.clip(sec['KEYCODE'].to_numpy(), 0, 254) + 1).astype(np.int32)
        origin = press[0]
        press = press - origin
        release = np.maximum(press, release - origin)
        sections.append({'press': press, 'release': release, 'keys': keys})
    return sections


def sample_unseen_users(
    num_users: int,
    min_sections: int,
    seed: int,
) -> list[tuple[str, list[dict]]]:
    """Sample users excluded from the training, validation, and test splits."""
    meta = joblib.load(META_PATH)
    excluded = (
        set(map(str, meta.get('train_user_ids', [])))
        | set(map(str, meta.get('val_user_ids', [])))
        | set(map(str, meta.get('test_user_ids', [])))
    )
    all_files = sorted(glob.glob(os.path.join(KEYSTROKE_DATA_DIR, '*.txt')))
    candidates = [p for p in all_files if participant_id(p) not in excluded]
    rng = random.Random(seed)
    rng.shuffle(candidates)

    users = []
    seen = set()
    for idx, path in enumerate(candidates, start=1):
        uid = participant_id(path)
        if uid in seen:
            continue
        secs = read_raw_sections(path)
        if len(secs) >= min_sections:
            seen.add(uid)
            users.append((uid, secs))
            if len(users) == num_users:
                break
        if idx % 1000 == 0:
            print(f'  [Sampling] Scanned {idx:,} files; collected {len(users)}/{num_users} users...')
    if len(users) < num_users:
        raise RuntimeError(f'Only {len(users)} unseen users were found; {num_users} required.')
    return users

def load_validation_users() -> list[tuple[str, list[dict]]]:
    """Load raw sections for validation users from metadata."""
    meta = joblib.load(META_PATH)
    val_ids = [str(u) for u in meta.get('val_user_ids', [])]
    users = []
    for uid in val_ids:
        path = os.path.join(KEYSTROKE_DATA_DIR, f'{uid}_keystrokes.txt')
        if not os.path.isfile(path):
            continue
        secs = read_raw_sections(path)
        if len(secs) > ENROLLMENT_SIZE:
            users.append((uid, secs))
    if len(users) < 20:
        raise RuntimeError(f'Insufficient validation users ({len(users)}).')
    return users

def apply_fifo_mask_and_unmask(
    press_ms: np.ndarray,
    release_ms: np.ndarray,
    k_mask: bytes,
    window_id: int,
    delta_max_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply a non-cumulative FIFO delay and return masked and unmasked events.

        t'_k = max(t_k + delta_k, t'_{k-1} + 1.0 ms)
    """
    n = len(press_ms)
    if delta_max_ms <= 0 or n == 0:
        return press_ms.copy(), release_ms.copy(), press_ms.copy(), release_ms.copy()

    stream = []
    for i in range(n):
        stream.append((float(press_ms[i]), 0, i, 'press'))
        stream.append((float(release_ms[i]), 1, i, 'release'))
    stream.sort()

    m_press = np.zeros(n, dtype=np.float64)
    m_rel = np.zeros(n, dtype=np.float64)
    u_press = np.zeros(n, dtype=np.float64)
    u_rel = np.zeros(n, dtype=np.float64)

    last_scheduled = float('-inf')
    for ev_idx, (t_ms, _, key_idx, kind) in enumerate(stream):
        delta_ms = compute_mask_delay_sec(k_mask, window_id, ev_idx, delta_max_ms) * 1000.0
        t_prime = max(t_ms + delta_ms, last_scheduled + 1.0)
        last_scheduled = t_prime
        t_unmasked = t_prime - delta_ms
        if kind == 'press':
            m_press[key_idx] = t_prime
            u_press[key_idx] = t_unmasked
        else:
            m_rel[key_idx] = t_prime
            u_rel[key_idx] = max(t_unmasked, u_press[key_idx])
            
    for i in range(1, n):
        if u_press[i] < u_press[i - 1]:
            u_press[i] = u_press[i - 1]
            if u_rel[i] < u_press[i]:
                u_rel[i] = u_press[i]

    return m_press, m_rel, u_press, u_rel


def build_profiles_from_sections(
    sections: list[dict],
    delta_max_ms: int,
    k_mask: bytes,
) -> tuple[dict, dict]:
    """Build non-adaptive and noise-corrected adaptive attacker profiles."""
    holds, flights = [], []
    holds_by_key: dict[str, list[float]] = {}
    flights_by_pair: dict[str, list[float]] = {}

    for sec_idx, sec in enumerate(sections):
        press, rel, keys = sec['press'], sec['release'], sec['keys']
        if delta_max_ms > 0:
            m_press, m_rel, _, _ = apply_fifo_mask_and_unmask(press, rel, k_mask, sec_idx, delta_max_ms)
        else:
            m_press, m_rel = press, rel

        sec_holds = np.maximum(0.0, m_rel - m_press)
        sec_flights = np.zeros(len(keys), dtype=np.float64)
        if len(keys) > 1:
            sec_flights[1:] = np.clip(m_press[1:] - m_rel[:-1], -500.0, 2000.0)

        for i in range(len(keys)):
            h = float(sec_holds[i])
            if h > 0.0:
                holds.append(h)
                holds_by_key.setdefault(str(int(keys[i])), []).append(h)
            if i > 0:
                f = float(sec_flights[i])
                flights.append(f)
                pair = f'{int(keys[i - 1])},{int(keys[i])}'
                flights_by_pair.setdefault(pair, []).append(f)

    if not holds or not flights:
        holds = [100.0]
        flights = [100.0]

    non_adaptive = {
        'holds': holds,
        'flights': flights,
        'holds_by_key': holds_by_key,
        'flights_by_pair': flights_by_pair,
    }

    noise_var = (delta_max_ms ** 2) / 6.0 if delta_max_ms > 0 else 0.0

    def _denoise_samples(vals: list[float], floor_val: float) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(np.mean(arr))
        var_obs = float(np.var(arr))
        if var_obs <= 1e-6:
            return np.clip(arr, floor_val, 1500.0).tolist()
        alpha = math.sqrt(max(100.0, var_obs - noise_var) / var_obs)
        shrunk = np.clip(mu + alpha * (arr - mu), floor_val, 1500.0)
        return shrunk.tolist()

    rng_adapt = np.random.default_rng(12345 + delta_max_ms)
    adapt_holds_by_key = {
        k: _denoise_samples(v, 15.0)
        for k, v in holds_by_key.items()
        if len(v) >= 5
    }
    adapt_flights_by_pair = {
        k: _denoise_samples(v, -250.0)
        for k, v in flights_by_pair.items()
        if len(v) >= 5
    }
    adaptive = {
        'holds': _denoise_samples(holds, 15.0),
        'flights': _denoise_samples(flights, -250.0),
        'holds_by_key': adapt_holds_by_key,
        'flights_by_pair': adapt_flights_by_pair,
    }
    return non_adaptive, adaptive


def pack_section_to_tensors(
    press: np.ndarray,
    release: np.ndarray,
    keys: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    L = min(len(keys), max_len)
    p = press[:L] - press[0]
    r = release[:L] - press[0]
    p = np.maximum.accumulate(p)
    r = np.maximum(r, p)
    k = keys[:L]
    log_t = timing_features(p, r)
    t_arr = np.zeros((max_len, 3), dtype=np.float32)
    k_arr = np.zeros((max_len,), dtype=np.int32)
    t_arr[:L] = (log_t - mean) / std
    k_arr[:L] = k
    return t_arr, k_arr


def events_to_arrays(events: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    press = np.array([e['press_ms'] for e in events], dtype=np.float64)
    rel = np.array([e['release_ms'] for e in events], dtype=np.float64)
    keys = np.array([e['key'] for e in events], dtype=np.int32)
    return press, rel, keys


def calibrate_eer_on_validation(
    model,
    val_users_data: list[tuple[str, list[dict]]],
    mean: np.ndarray,
    std: np.ndarray,
    max_len: int,
) -> tuple[float, float]:
    """Calibrate the EER threshold only on validation data for this model."""
    all_t, all_k, all_u = [], [], []
    for u_idx, (_, secs) in enumerate(val_users_data):
        for s in secs:
            t_arr, k_arr = pack_section_to_tensors(s['press'], s['release'], s['keys'], mean, std, max_len)
            all_t.append(t_arr)
            all_k.append(k_arr)
            all_u.append(u_idx)

    emb = model.predict(
        {'timing': np.stack(all_t), 'keys': np.stack(all_k)},
        batch_size=256,
        verbose=0,
    )
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    users = np.asarray(all_u, dtype=np.int32)

    centroids, probes = {}, []
    for u in np.unique(users):
        rows = np.flatnonzero(users == u)
        if len(rows) <= ENROLLMENT_SIZE:
            continue
        c = emb[rows[:ENROLLMENT_SIZE]].mean(axis=0)
        centroids[u] = c / np.linalg.norm(c)
        for r in rows[ENROLLMENT_SIZE:]:
            probes.append((u, emb[r]))

    uid_list = sorted(centroids.keys())
    c_mat = np.stack([centroids[u] for u in uid_list], axis=0)
    uid_to_idx = {u: i for i, u in enumerate(uid_list)}

    gen_scores, imp_scores = [], []
    for u, p in probes:
        sims = c_mat @ p
        idx = uid_to_idx[u]
        gen_scores.append(sims[idx])
        imp_scores.append(np.delete(sims, idx))

    gen = np.asarray(gen_scores, dtype=np.float64)
    imp = np.concatenate(imp_scores)
    thresholds = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 2000)
    eer, threshold = compute_eer(gen, imp, thresholds)
    return threshold, eer


def cluster_bootstrap_ci(df_cond: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Return a 95% user-clustered bootstrap confidence interval."""
    return clustered_bootstrap_ci(df_cond, 'user_id', n_boot=n_boot, seed=seed)


def evaluate_model(
    model_path: Path,
    val_users_data: list[tuple[str, list[dict]]],
    users_data: list[tuple[str, list[dict]]],
    deltas: list[int],
    phrase: str,
    seed: int,
) -> list[dict]:
    meta = load_model_metadata(model_path)
    mean, std = scaler(meta)
    model = tf.keras.models.load_model(model_path, custom_objects={'MaskedPooling': MaskedPooling})
    max_len = model_sequence_length(model, meta)
    emb_dim = int(model.output_shape[-1])
    model_label = f'L{max_len}_D{emb_dim}_{model_path.stem}'

    print(f'\n=== Model: {model_label} ===')
    threshold, val_eer = calibrate_eer_on_validation(model, val_users_data, mean, std, max_len)
    print(f'  EER threshold (eval_val): {threshold:.4f} (EER={val_eer * 100:.2f}%)')

    # Enroll one centroid per user.
    enroll_t, enroll_k, enroll_u = [], [], []
    for u_idx, (uid, secs) in enumerate(users_data):
        for s in secs[:ENROLLMENT_SIZE]:
            t_arr, k_arr = pack_section_to_tensors(s['press'], s['release'], s['keys'], mean, std, max_len)
            enroll_t.append(t_arr)
            enroll_k.append(k_arr)
            enroll_u.append(u_idx)

    enroll_emb = model.predict(
        {'timing': np.stack(enroll_t), 'keys': np.stack(enroll_k)},
        batch_size=256,
        verbose=0,
    )
    enroll_emb = enroll_emb / np.maximum(np.linalg.norm(enroll_emb, axis=1, keepdims=True), 1e-12)

    centroids = {}
    for u_idx in range(len(users_data)):
        rows = [i for i, u in enumerate(enroll_u) if u == u_idx]
        c = enroll_emb[rows].mean(axis=0)
        centroids[u_idx] = c / np.linalg.norm(c)

    # Fixed-delay bot profile.
    bot_profile = {
        'holds': [100.0],
        'flights': [100.0],
        'holds_by_key': {},
        'flights_by_pair': {},
    }
    bot_events = schedule.generate(phrase[:max_len], bot_profile, seed, 'empirical')
    bot_p, bot_r, bot_k = events_to_arrays(bot_events)
    bot_t_arr, bot_k_arr = pack_section_to_tensors(bot_p, bot_r, bot_k, mean, std, max_len)

    batch_t, batch_k, meta_rows = [], [], []

    def _add_probe(u_idx: int, uid: str, condition: str, delta: int, t_arr: np.ndarray, k_arr: np.ndarray):
        batch_t.append(t_arr)
        batch_k.append(k_arr)
        meta_rows.append({
            'model': model_label,
            'max_len': max_len,
            'emb_dim': emb_dim,
            'threshold': threshold,
            'user_id': uid,
            'u_idx': u_idx,
            'condition': condition,
            'delta_max_ms': delta,
        })

    n_users = len(users_data)
    for u_idx, (uid, secs) in enumerate(users_data):
        probe_sec = secs[ENROLLMENT_SIZE]
        attacker_secs = secs[ENROLLMENT_SIZE + 1:]

        t_gen, k_gen = pack_section_to_tensors(
            probe_sec['press'], probe_sec['release'], probe_sec['keys'], mean, std, max_len
        )
        _add_probe(u_idx, uid, 'genuine_raw', 0, t_gen, k_gen)

        for offset in (1, 2):
            other_sec = users_data[(u_idx + offset) % n_users][1][ENROLLMENT_SIZE]
            t_oth, k_oth = pack_section_to_tensors(
                other_sec['press'], other_sec['release'], other_sec['keys'], mean, std, max_len
            )
            _add_probe(u_idx, uid, 'other_user_raw', 0, t_oth, k_oth)

        _add_probe(u_idx, uid, 'dumb_bot', 0, bot_t_arr, bot_k_arr)

        k_mask = hashlib.sha256(f'offline-eval-v1|{uid}|{seed}'.encode('ascii')).digest()
        for delta in deltas:
            non_adapt, adapt = build_profiles_from_sections(attacker_secs, delta, k_mask)

            ev_na = schedule.generate(phrase[:max_len], non_adapt, seed + u_idx, 'empirical')
            p_na, r_na, k_na = events_to_arrays(ev_na)
            t_na, k_na_t = pack_section_to_tensors(p_na, r_na, k_na, mean, std, max_len)
            cond_na = 'target_profile' if delta == 0 else f'target_profile_masked_{delta}ms'
            _add_probe(u_idx, uid, cond_na, delta, t_na, k_na_t)

            if delta > 0:
                ev_ad = schedule.generate(phrase[:max_len], adapt, seed + u_idx, 'empirical')
                p_ad, r_ad, k_ad = events_to_arrays(ev_ad)
                t_ad, k_ad_t = pack_section_to_tensors(p_ad, r_ad, k_ad, mean, std, max_len)
                _add_probe(u_idx, uid, f'target_profile_adaptive_{delta}ms', delta, t_ad, k_ad_t)

                m_p, m_r, u_p, u_r = apply_fifo_mask_and_unmask(
                    probe_sec['press'], probe_sec['release'], k_mask, window_id=999, delta_max_ms=delta
                )
                t_unm, k_unm = pack_section_to_tensors(u_p, u_r, probe_sec['keys'], mean, std, max_len)
                _add_probe(u_idx, uid, f'genuine_hitm_unmasked_{delta}ms', delta, t_unm, k_unm)

                t_msk, k_msk = pack_section_to_tensors(m_p, m_r, probe_sec['keys'], mean, std, max_len)
                _add_probe(u_idx, uid, f'genuine_hitm_masked_{delta}ms', delta, t_msk, k_msk)

    print(f'  Running inference for {len(meta_rows):,} trials...')
    probe_emb = model.predict(
        {'timing': np.stack(batch_t), 'keys': np.stack(batch_k)},
        batch_size=256,
        verbose=0,
    )
    probe_emb = probe_emb / np.maximum(np.linalg.norm(probe_emb, axis=1, keepdims=True), 1e-12)

    results = []
    for row, emb in zip(meta_rows, probe_emb):
        score = float(np.dot(emb, centroids[row['u_idx']]))
        row['score'] = score
        row['accepted'] = int(score >= threshold)
        del row['u_idx']
        results.append(row)

    return results


def main():
    parser = argparse.ArgumentParser(description='Large-scale offline evaluation for multiple models and unseen targets.')
    parser.add_argument('--models', type=Path, nargs='+', required=True, help='Paths to .keras/.h5 models')
    parser.add_argument('--num-users', type=int, default=500, help='Number of new, disjoint targets (default: 500)')
    parser.add_argument('--deltas', type=int, nargs='+', default=[0, 30, 45, 60, 75, 90, 100, 120])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out-dir', type=Path, default=OFFLINE_RESULTS_DIR)
    args = parser.parse_args()

    if any((args.out_dir / name).exists() for name in ('offline_trials.csv', 'offline_summary.csv')):
        parser.error('Output CSV already exists; choose a different --out-dir to preserve previous results.')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    min_sections = ENROLLMENT_SIZE + 4
    print(f'[*] Sampling {args.num_users} new users (minimum {min_sections} sections)...')
    users_data = sample_unseen_users(args.num_users, min_sections, args.seed)
    print(f'[+] Collected {len(users_data)} disjoint users.')

    print('[*] Loading validation users (eval_val)...')
    val_users_data = load_validation_users()

    all_rows = []
    for model_path in args.models:
        all_rows.extend(evaluate_model(model_path, val_users_data, users_data, args.deltas, DEFAULT_PHRASE, args.seed))

    df = pd.DataFrame(all_rows)
    trials_csv = args.out_dir / 'offline_trials.csv'
    df.to_csv(trials_csv, index=False)

    summary_rows = []
    for (model_name, condition, delta), grp in df.groupby(['model', 'condition', 'delta_max_ms'], sort=False):
        ci_low, ci_high = cluster_bootstrap_ci(grp, n_boot=1000, seed=args.seed)
        summary_rows.append({
            'model': model_name,
            'condition': condition,
            'delta_max_ms': delta,
            'n_trials': len(grp),
            'n_users': grp['user_id'].nunique(),
            'accepted': int(grp['accepted'].sum()),
            'acceptance_rate': float(grp['accepted'].mean()),
            'ci95_low_cluster': ci_low,
            'ci95_high_cluster': ci_high,
            'score_median': float(grp['score'].median()),
            'threshold': float(grp['threshold'].iloc[0]),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = args.out_dir / 'offline_summary.csv'
    summary_df.to_csv(summary_csv, index=False)
    print(f'\n[+] Saved results: {trials_csv} and {summary_csv}')
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()