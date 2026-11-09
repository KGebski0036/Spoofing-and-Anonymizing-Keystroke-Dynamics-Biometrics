import argparse
import os
import sys
from pathlib import Path

import numpy as np
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from settings import *

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='keystroke')
class MaskedPooling(tf.keras.layers.Layer):
    def call(self, inputs):
        features, keys = inputs
        mask = tf.cast(tf.not_equal(keys, 0), features.dtype)[..., None]
        count = tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
        mean = tf.reduce_sum(features * mask, axis=1) / count
        maximum = tf.reduce_max(features + (mask - 1.0) * 1e4, axis=1)
        return tf.concat([mean, maximum], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][-1] * 2)


def main():
    parser = argparse.ArgumentParser(description='Generate an enrollment centroid.')
    parser.add_argument('--user', type=int, default=0)
    parser.add_argument('--output', help='Output path; defaults to biometric_centroid_USER.npy.')
    args = parser.parse_args()
    with np.load(EVALUATION_DATA_PATH) as dataset:
        timing = dataset['timing']
        keys = dataset['keys']
        users = dataset['user']

    if timing.ndim != 3 or timing.shape[1:] != (80, 3):
        raise ValueError(f"Expected timing shape [N, 80, 3], got {timing.shape}.")
    if keys.shape != timing.shape[:2]:
        raise ValueError(f"Expected keys shape {timing.shape[:2]}, got {keys.shape}.")
    if users.shape != (timing.shape[0],):
        raise ValueError(f"Expected user shape {(timing.shape[0],)}, got {users.shape}.")

    user_rows = np.flatnonzero(users == args.user)[:ENROLLMENT_SIZE]
    if len(user_rows) != ENROLLMENT_SIZE:
        raise ValueError(
            f"User {args.user} has {len(user_rows)} sections; "
            f"{ENROLLMENT_SIZE} are required."
        )

    model = tf.keras.models.load_model(ENCODER_PATH)
    embeddings = model.predict(
        {
            'timing': timing[user_rows],
            'keys': keys[user_rows].astype(np.int32),
        },
        verbose=0,
    )
    if embeddings.shape != (ENROLLMENT_SIZE, EMBEDDING_DIM):
        raise ValueError(
            f"Expected embedding shape {(ENROLLMENT_SIZE, EMBEDDING_DIM)}, "
            f"got {embeddings.shape}."
        )

    centroid = embeddings.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The mean embedding cannot be L2-normalized.")
    centroid = centroid / norm

    os.makedirs(ATTACK_RESULTS_DIR, exist_ok=True)
    output_path = args.output or os.path.join(
        ATTACK_RESULTS_DIR, f'biometric_centroid_{args.user}.npy'
    )
    np.save(output_path, centroid)


if __name__ == '__main__':
    main()
