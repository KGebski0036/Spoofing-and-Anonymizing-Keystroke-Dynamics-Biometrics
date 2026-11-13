import csv
import glob
import os
import random
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from settings import *
from shared_logic import timing_features
from shared_logic.model_metadata import file_sha256

COLUMNS = ['TEST_SECTION_ID', 'KEYSTROKE_ID', 'PRESS_TIME', 'RELEASE_TIME', 'KEYCODE']

def participant_id(path):
    return os.path.basename(path).split('_')[0]

def read_sections(path):
    try:
        events = pd.read_csv(
            path,
            sep='\t',
            usecols=COLUMNS,
            encoding='latin-1',
            quoting=csv.QUOTE_NONE,
            on_bad_lines='skip',
        )
    except (OSError, ValueError, pd.errors.ParserError):
        return []

    events = events.apply(pd.to_numeric, errors='coerce').dropna()
    sections = []
    for _, section in events.groupby('TEST_SECTION_ID', sort=False):
        if len(section) < MIN_SECTION_KEYSTROKES:
            continue

        section = section.sort_values(['PRESS_TIME', 'KEYSTROKE_ID']).iloc[:MAX_SECTION_LEN]
        press = section['PRESS_TIME'].to_numpy(dtype=np.float64)
        release = section['RELEASE_TIME'].to_numpy(dtype=np.float64)

        timing = timing_features(press, release)
        keys = (np.clip(section['KEYCODE'].to_numpy(), 0, 254) + 1).astype(np.int16)
        sections.append((timing, keys))
    return sections

def collect_users(paths, wanted, min_sections):
    users = []
    seen = set()
    for index, path in enumerate(paths, start=1):
        user_id = participant_id(path)
        if user_id in seen:
            continue
        sections = read_sections(path)
        if len(sections) >= min_sections:
            seen.add(user_id)
            users.append((user_id, sections))
            if len(users) == wanted:
                break
        if index % 1000 == 0:
            print(f'   Scanned {index:,} files, kept {len(users):,} participants.')
    return users

def pack(users):
    total = sum(len(sections) for _, sections in users)
    timing = np.zeros((total, MAX_SECTION_LEN, 3), dtype=np.float32)
    keys = np.zeros((total, MAX_SECTION_LEN), dtype=np.int16)
    user_index = np.zeros(total, dtype=np.int32)

    row = 0
    for index, (_, sections) in enumerate(users):
        for section_timing, section_keys in sections:
            length = len(section_keys)
            timing[row, :length] = section_timing
            keys[row, :length] = section_keys
            user_index[row] = index
            row += 1
    return timing, keys, user_index

def apply_scaler(timing, keys, mean, std):
    scaled = (timing - mean) / std
    scaled[keys == 0] = 0
    return scaled.astype(np.float32)

def main():
    dataset_paths = (TRAIN_DATA_PATH, VALIDATION_DATA_PATH, EVALUATION_DATA_PATH)
    if len({path.resolve() for path in dataset_paths}) != len(dataset_paths):
        raise ValueError('Training, validation and test paths must be different.')
    if len({path.name for path in dataset_paths}) != len(dataset_paths):
        raise ValueError('Training, validation and test file names must be distinct for metadata fingerprints.')
    all_files = sorted(glob.glob(os.path.join(KEYSTROKE_DATA_DIR, '*.txt')))
    if not all_files:
        raise FileNotFoundError(f"No .txt files found in '{KEYSTROKE_DATA_DIR}'.")
    rng = random.Random(RANDOM_SEED)

    print('1. Selecting random evaluation participants')
    if EVAL_USERS < 4:
        raise ValueError('At least four evaluation participants are required for the validation/test split.')
    evaluation_pool = all_files[:]
    rng.shuffle(evaluation_pool)
    eval_min_sections = max(MIN_SECTIONS, max(ENROLL_SIZES_TO_TEST) + 1)
    eval_users = collect_users(evaluation_pool, EVAL_USERS, eval_min_sections)
    if len(eval_users) != EVAL_USERS:
        raise ValueError(f'Expected {EVAL_USERS} distinct evaluation participants with at least '
                         f'{eval_min_sections} sections; found {len(eval_users)}.')
    split_at = len(eval_users) // 2
    val_users, test_users = eval_users[:split_at], eval_users[split_at:]
    print(f'   Validation participants: {len(val_users)}, hold-out test participants: {len(test_users)}')

    print('2. Selecting training participants (disjoint from evaluation)')
    eval_ids = {user_id for user_id, _ in eval_users}
    train_pool = [path for path in all_files if participant_id(path) not in eval_ids]
    rng.shuffle(train_pool)
    train_users = collect_users(train_pool, TRAIN_USERS, MIN_SECTIONS)
    if not train_users:
        raise ValueError('No training participants met the section requirements.')
    print(f'   Training participants: {len(train_users):,}')

    print('3. Building padded arrays and scaling from training data only')
    train_timing, train_keys, train_user_id = pack(train_users)
    eval_timing_val, eval_keys_val, eval_user_val = pack(val_users)
    eval_timing_test, eval_keys_test, eval_user_test = pack(test_users)

    valid_steps = train_timing[train_keys > 0]
    mean = valid_steps.mean(axis=0).astype(np.float32)
    std = (valid_steps.std(axis=0) + 1e-6).astype(np.float32)

    train_timing = apply_scaler(train_timing, train_keys, mean, std)
    eval_timing_val = apply_scaler(eval_timing_val, eval_keys_val, mean, std)
    eval_timing_test = apply_scaler(eval_timing_test, eval_keys_test, mean, std)

    os.makedirs(EMBEDDING_DATA_DIR, exist_ok=True)
    np.savez(TRAIN_DATA_PATH,
             timing=train_timing, keys=train_keys, user=train_user_id)
    np.savez(VALIDATION_DATA_PATH, timing=eval_timing_val, keys=eval_keys_val, user=eval_user_val)
    np.savez(EVALUATION_DATA_PATH, timing=eval_timing_test, keys=eval_keys_test, user=eval_user_test)

    joblib.dump(
        {
            'mean': mean,
            'std': std,
            'train_user_ids': [user_id for user_id, _ in train_users],
            'val_user_ids': [user_id for user_id, _ in val_users],
            'test_user_ids': [user_id for user_id, _ in test_users],
            'dataset_sha256': {
                path.name: file_sha256(path)
                for path in dataset_paths
            },
        },
        META_PATH,
    )
    print(f"Saved {len(train_user_id):,} training, {len(eval_user_val):,} validation and "
          f"{len(eval_user_test):,} test sections to '{EMBEDDING_DATA_DIR}'.")


if __name__ == '__main__':
    main()
