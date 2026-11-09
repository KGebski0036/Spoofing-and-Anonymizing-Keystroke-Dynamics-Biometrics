import json
import os
import random

import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from settings import *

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
    impostor = np.concatenate([probes @ cal_centers[(i + 1) % len(cal_centers)] for i, probes in enumerate(cal_probes)])

    thresholds = np.unique(np.concatenate([genuine, impostor]))
    errors = [(abs(np.mean(impostor >= t) - np.mean(genuine < t)), float(t)) for t in thresholds]
    
    return min(errors, key=lambda x: x[0])[1]

def build_config(path=EVALUATION_DATA_PATH):

    print("Calculating dynamic threshold from calibration users...")
    dynamic_threshold = find_eer_threshold(ENCODER_PATH, path, CALIBRATION_USERS, ENROLLMENT_SIZE)
    print(f"Optimal EER threshold found: {dynamic_threshold:.6f}")

    with np.load(path) as data:
        users, counts = np.unique(data['user'], return_counts=True)
   
    eligible = [int(user) for user, count in zip(users, counts)
                if user not in EXCLUDED_USERS and count > ENROLLMENT_SIZE]

    targets = sorted(random.Random(RANDOM_SEED).sample(eligible, TARGET_USERS_COUNT))

    return {
        'version': 1,
        'seed': RANDOM_SEED,
        'calibration_threshold': dynamic_threshold,
        'target_user_ids': targets,
        'calibration_user_ids': CALIBRATION_USERS,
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
