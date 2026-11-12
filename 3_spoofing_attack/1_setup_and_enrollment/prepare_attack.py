from importlib.resources import path
import json
import os
import random

import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from settings import *
from shared_logic import custom_layers

def find_eer_threshold(model_path, data_path, calibration_users, enroll_size):
    with np.load(data_path) as data:
        timing, keys, users = data['timing'], data['keys'], data['user']
        
    model = tf.keras.models.load_model(model_path)
    cal_centers, cal_probes = [], []
    
    for user in calibration_users:
        user_rows = np.flatnonzero(users == user)
        if len(user_rows) <= enroll_size:
            continue
            
        enroll = user_rows[:enroll_size]
        probe = user_rows[enroll_size:]
        
        enroll_emb = model.predict({'timing': timing[enroll], 'keys': keys[enroll].astype(np.int32)}, verbose=0)
        probe_emb = model.predict({'timing': timing[probe], 'keys': keys[probe].astype(np.int32)}, verbose=0)
        
        centroid = enroll_emb.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        
        probe_emb = probe_emb / np.linalg.norm(probe_emb, axis=1, keepdims=True)
        
        cal_centers.append(centroid)
        cal_probes.append(probe_emb)
        
    genuine = np.concatenate([probes @ cal_centers[i] for i, probes in enumerate(cal_probes)])
    
    impostor = np.concatenate([
        probes @ cal_centers[j] 
        for i, probes in enumerate(cal_probes) 
        for j in range(len(cal_centers)) 
        if i != j
    ])

    thresholds = np.unique(np.concatenate([genuine, impostor]))
    errors = [(abs(np.mean(impostor >= t) - np.mean(genuine < t)), float(t)) for t in thresholds]
    
    return min(errors, key=lambda x: x[0])[1]

def build_config(path=EVALUATION_DATA_PATH):
    with np.load(path) as data:
        users, counts = np.unique(data['user'], return_counts=True)
   
    eligible = [int(user) for user, count in zip(users, counts) if count > ENROLLMENT_SIZE]

    available_for_calibration = len(eligible) - TARGET_USERS_COUNT
    if available_for_calibration < 15:
        raise ValueError(f"Too few calibration users: {len(eligible)}, "
                         f"targets: {TARGET_USERS_COUNT}, remaining: {available_for_calibration}.")
        
    calibration_pool_size = min(CALIBRATION_POOL_SIZE, available_for_calibration)
    
    calibration_users = eligible[:calibration_pool_size]
    test_pool = eligible[calibration_pool_size:]

    print("Calculating dynamic threshold from calibration users...")
    dynamic_threshold = find_eer_threshold(ENCODER_PATH, path, calibration_users, ENROLLMENT_SIZE)
    print(f"Optimal EER threshold found: {dynamic_threshold:.6f}")

    targets = sorted(random.Random(RANDOM_SEED).sample(test_pool, TARGET_USERS_COUNT))

    model = tf.keras.models.load_model(ENCODER_PATH)
    embedding_dim = int(model.output_shape[-1])
    timing_shape = getattr(model, 'input_shape', None)
    if isinstance(timing_shape, dict) and 'timing' in timing_shape:
        max_section_len = int(timing_shape['timing'][1])
    elif isinstance(timing_shape, list) and len(timing_shape) > 0:
        max_section_len = int(timing_shape[0][1])
    else:
        max_section_len = MAX_SECTION_LEN

    return {
        'seed': RANDOM_SEED,
        'max_section_len': max_section_len,
        'embedding_dim': embedding_dim,
        'calibration_threshold': dynamic_threshold,
        'target_user_ids': targets,
        'calibration_user_ids': calibration_users,
        'enrollment_sections': ENROLLMENT_SIZE,
        'phrases': PHRASES,
        'trial_seeds': list(range(TRIALS_PER_PHRASE)),
    }


def main():

    
    config = build_config()
    with ATTACK_CONFIG_PATH.open('x', encoding='utf-8') as file:
        json.dump(config, file, indent=2)
    print(f'Saved {len(config["target_user_ids"])} users and {len(PHRASES)} phrases to {ATTACK_CONFIG_PATH}')


if __name__ == '__main__':
    main()
