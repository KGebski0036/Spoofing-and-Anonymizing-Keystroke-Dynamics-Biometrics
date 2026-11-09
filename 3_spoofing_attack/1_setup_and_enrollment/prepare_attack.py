import json
import random

import numpy as np

from settings import *

def build_config(path=EVALUATION_DATA_PATH):
    with np.load(path) as data:
        users, counts = np.unique(data['user'], return_counts=True)
   
    eligible = [int(user) for user, count in zip(users, counts)
                if user not in EXCLUDED_USERS and count > ENROLLMENT_SIZE]

    targets = sorted(random.Random(RANDOM_SEED).sample(eligible, TARGET_USERS_COUNT))

    return {
        'version': 1,
        'seed': RANDOM_SEED,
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
