import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic.hitm_protocol import MAX_DELTA_MS_CAP, compute_mask_delay_sec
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


def apply_fifo_mask_to_section(
    holds_ms: np.ndarray,
    flights_ms: np.ndarray,
    k_mask: bytes,
    window_id: int,
    delta_max_ms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Symuluje przechwycenie ruchu przez keylogger w obecności urządzenia HitM
    działającego w trybie AUTONOMOUS z modelem kolejki FIFO:
        t'_k = max(t_k, t'_{k-1}) + delta_{w, k},  delta_{w, k} in [0, delta_max_ms].
    """
    n = len(holds_ms)
    if n == 0 or delta_max_ms <= 0:
        return holds_ms.copy(), flights_ms.copy()

    press_ms = np.zeros(n, dtype=np.float64)
    release_ms = np.zeros(n, dtype=np.float64)
    release_ms[0] = max(0.0, float(holds_ms[0]))
    for i in range(1, n):
        press_ms[i] = max(press_ms[i - 1], release_ms[i - 1] + float(flights_ms[i]))
        release_ms[i] = press_ms[i] + max(0.0, float(holds_ms[i]))

    # Strumień chronologiczny (0 = press, 1 = release zapewnia poprawną kolejność przy HT = 0)
    stream = []
    for i in range(n):
        stream.append((press_ms[i], 0, i, 'press'))
        stream.append((release_ms[i], 1, i, 'release'))
    stream.sort()

    masked_press = np.zeros(n, dtype=np.float64)
    masked_release = np.zeros(n, dtype=np.float64)
    last_scheduled = float('-inf')
    for event_idx, (t_ms, _, key_idx, kind) in enumerate(stream):
        delta_ms = compute_mask_delay_sec(k_mask, window_id, event_idx, delta_max_ms) * 1000.0
        t_prime = max(t_ms + delta_ms, last_scheduled + 1.0)
        last_scheduled = t_prime
        if kind == 'press':
            masked_press[key_idx] = t_prime
        else:
            masked_release[key_idx] = t_prime

    new_holds = np.maximum(0.0, masked_release - masked_press)
    new_flights = np.zeros(n, dtype=np.float64)
    if n > 1:
        # Ograniczenie do dziedziny ekstraktora cech [-500, 2000] ms gwarantuje skończoność log1p(UD + 500)
        new_flights[1:] = np.clip(masked_press[1:] - masked_release[:-1], -500.0, 2000.0)
    return new_holds, new_flights


def _session_mask_key(mask_seed: int | None) -> bytes:
    if mask_seed is None:
        return secrets.token_bytes(32)
    return hashlib.sha256(f'hitm-autonomous-seed-v1|{int(mask_seed)}'.encode('ascii')).digest()


def build_profile(user, model_path, mask_delta_max_ms: int = 0, mask_seed: int | None = None):
    if not (0 <= int(mask_delta_max_ms) <= MAX_DELTA_MS_CAP):
        raise ValueError(f'--mask-delta-max-ms must be in [0, {MAX_DELTA_MS_CAP}].')
    mask_delta_max_ms = int(mask_delta_max_ms)

    timing, keys, users, mean, std = load_data(model_path)
    enrolled_rows, attacker_rows = enrollment_rows(users, user)

    # Jawna gwarancja braku wycieku danych między centroidem a profilem napastnika
    if set(enrolled_rows.tolist()) & set(attacker_rows.tolist()):
        raise RuntimeError('Data leakage detected: enrollment and attacker rows overlap.')

    holds, flights, holds_by_key, flights_by_pair = [], [], {}, {}
    k_mask = _session_mask_key(mask_seed) if mask_delta_max_ms > 0 else b''

    for section_idx, row in enumerate(attacker_rows):
        count = int(np.count_nonzero(keys[row]))
        if count == 0:
            continue
        raw = np.expm1(timing[row, :count] * std + mean)
        section_holds = np.maximum(0.0, raw[:, 0].astype(np.float64))
        section_flights = np.zeros(count, dtype=np.float64)
        if count > 1:
            section_flights[1:] = raw[1:, 1].astype(np.float64) - 500.0

        if mask_delta_max_ms > 0:
            section_holds, section_flights = apply_fifo_mask_to_section(
                section_holds,
                section_flights,
                k_mask=k_mask,
                window_id=section_idx,
                delta_max_ms=mask_delta_max_ms,
            )

        for index in range(count):
            hold = float(section_holds[index])
            if hold > 0.0:
                holds.append(hold)
                holds_by_key.setdefault(str(int(keys[row, index])), []).append(hold)
            if index:
                flight = float(section_flights[index])
                flights.append(flight)
                pair = f'{int(keys[row, index - 1])},{int(keys[row, index])}'
                flights_by_pair.setdefault(pair, []).append(flight)

    if not holds or not flights:
        raise ValueError('Insufficient disjoint attacker timings to build a profile.')

    log_hold = np.log1p(np.asarray(holds, dtype=np.float64))
    log_flight = np.log1p(np.clip(np.asarray(flights, dtype=np.float64), -500.0, None) + 500.0)

    return {
        'user_id': int(user),
        'profile_rows': attacker_rows.tolist(),
        'mask_delta_max_ms': mask_delta_max_ms,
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
    parser = argparse.ArgumentParser(description='Extract hardware spoofing profile from disjoint dataset sections.')
    parser.add_argument('--output', type=Path, required=True, help='Path to save the generated JSON profile.')
    parser.add_argument('--user', type=int, default=0, help='Target user ID to profile.')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument(
        '--mask-delta-max-ms',
        type=int,
        default=0,
        help='Opcjonalna symulacja maskowania FIFO (AUTONOMOUS) z amplitudą delta_max [ms]; 0 = brak maskowania.',
    )
    parser.add_argument(
        '--mask-seed',
        type=int,
        default=None,
        help='Opcjonalne ziarno klucza maskującego dla deterministycznych testów (domyślnie losowy klucz CSPRNG).',
    )
    args = parser.parse_args()

    profile = build_profile(
        args.user,
        args.model,
        mask_delta_max_ms=args.mask_delta_max_ms,
        mask_seed=args.mask_seed,
    )
    save_json(args.output, profile)
    mask_info = f' (FIFO mask delta_max={args.mask_delta_max_ms} ms)' if args.mask_delta_max_ms > 0 else ''
    print(f'Profile for user {args.user}{mask_info} saved to {args.output}')


if __name__ == '__main__':
    main()