import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic import MaskedPooling
from shared_logic.model_metadata import load_evaluation_data
from shared_logic.template_protection import protect_embedding

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf


def parse_arguments():
    parser = argparse.ArgumentParser(description='Generate an enrollment centroid.')
    parser.add_argument('--user', type=int, default=0)
    parser.add_argument('--output', help='Output path; defaults to biometric_centroid_USER.npy.')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--salt', type=str, default=None,
                        help='Optional per-user secret salt for orthogonal template protection.')
    return parser.parse_args()


def load_dataset(model_path):
    timing, keys, users, _, _ = load_evaluation_data(EVALUATION_DATA_PATH, META_PATH, model_path)

    if keys.shape != timing.shape[:2]:
        raise ValueError(f"Expected keys shape {timing.shape[:2]}, got {keys.shape}.")
    if users.shape != (timing.shape[0],):
        raise ValueError(f"Expected user shape {(timing.shape[0],)}, got {users.shape}.")

    return timing, keys, users


def extract_user_sections(timing, keys, users, target_user):
    user_rows = np.flatnonzero(users == target_user)[:ENROLLMENT_SIZE]
    if len(user_rows) != ENROLLMENT_SIZE:
        raise ValueError(
            f"User {target_user} has {len(user_rows)} sections; "
            f"{ENROLLMENT_SIZE} are required."
        )
    return timing[user_rows], keys[user_rows]


def compute_embeddings(timing_sections, key_sections, model_path):
    model = tf.keras.models.load_model(model_path)
    embeddings = model.predict(
        {
            'timing': timing_sections,
            'keys': key_sections.astype(np.int32),
        },
        verbose=0,
    )
    expected_dim = int(model.output_shape[-1])
    if embeddings.shape != (ENROLLMENT_SIZE, expected_dim):
        raise ValueError(
            f"Expected embedding shape {(ENROLLMENT_SIZE, expected_dim)}, "
            f"got {embeddings.shape}."
        )
    return embeddings


def calculate_centroid(embeddings):
    centroid = embeddings.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The mean embedding cannot be L2-normalized.")
    return centroid / norm


def save_centroid(centroid, target_user, custom_output_path):
    os.makedirs(ATTACK_RESULTS_DIR, exist_ok=True)
    output_path = custom_output_path if custom_output_path else os.path.join(
        ATTACK_RESULTS_DIR, f'biometric_centroid_{target_user}.npy'
    )
    np.save(output_path, centroid)
    print(f"Centroid saved to {output_path}")


def main():
    args = parse_arguments()
    timing, keys, users = load_dataset(args.model)
    
    user_timing, user_keys = extract_user_sections(timing, keys, users, args.user)
    embeddings = compute_embeddings(user_timing, user_keys, args.model)
    centroid = calculate_centroid(embeddings)
    centroid = protect_embedding(centroid, args.salt)
    
    save_centroid(centroid, args.user, args.output)


if __name__ == '__main__':
    main()