import csv
import glob
import json
import os

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_curve
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Concatenate, Conv1D, Dense, Dropout, Embedding, Input, LayerNormalization,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'embedding_data_20k')

EPOCHS = 40
RANDOM_SEED = 42

KEY_VOCAB_SIZE = 257
KEY_EMBEDDING_DIM = 16
EMBEDDING_DIM = 128
COSINE_SCALE = 30.0
COSINE_MARGIN = 0.1
VALIDATION_SECTIONS_PER_USER = 2
BATCH_SIZE = 256
ENROLL_SIZES = (1, 3, 5, 8)
EVAL_REPEATS = 20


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


@tf.keras.utils.register_keras_serializable(package='keystroke')
class CosineClassifier(tf.keras.layers.Layer):
    def __init__(self, classes, scale=COSINE_SCALE, **kwargs):
        super().__init__(**kwargs)
        self.classes = classes
        self.scale = scale

    def build(self, input_shape):
        self.weights_matrix = self.add_weight(
            name='class_weights',
            shape=(input_shape[-1], self.classes),
            initializer='glorot_uniform',
        )

    def call(self, inputs):
        embeddings = tf.math.l2_normalize(inputs, axis=-1)
        class_weights = tf.math.l2_normalize(self.weights_matrix, axis=0)
        return self.scale * tf.matmul(embeddings, class_weights)

    def get_config(self):
        config = super().get_config()
        config.update({'classes': self.classes, 'scale': self.scale})
        return config


def build_encoder(sequence_length, feature_count):
    timing = Input(shape=(sequence_length, feature_count), name='timing')
    keys = Input(shape=(sequence_length,), dtype='int32', name='keys')

    x = Concatenate()([timing, Embedding(KEY_VOCAB_SIZE, KEY_EMBEDDING_DIM)(keys)])
    for filters, kernel_size in ((64, 3), (128, 3), (128, 5)):
        x = Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
        x = LayerNormalization()(x)
    x = MaskedPooling()([x, keys])
    x = Dropout(0.3)(x)
    embedding = Dense(EMBEDDING_DIM, name='typing_embedding')(x)
    return Model([timing, keys], embedding, name='encoder')


def build_training_model(encoder, class_count):
    logits = CosineClassifier(class_count)(encoder(encoder.inputs))
    model = Model(encoder.inputs, logits)

    def margin_loss(labels, logits):
        one_hot = tf.one_hot(tf.cast(labels, tf.int32), class_count)
        adjusted = logits - COSINE_SCALE * COSINE_MARGIN * one_hot
        return tf.keras.losses.categorical_crossentropy(one_hot, adjusted, from_logits=True)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=margin_loss,
        metrics=['sparse_categorical_accuracy'],
    )
    return model


def make_dataset(timing, keys, labels, shuffle, seed):
    dataset = tf.data.Dataset.from_tensor_slices((
        {'timing': timing, 'keys': keys.astype(np.int32)},
        labels.astype(np.int32),
    ))
    if shuffle:
        dataset = dataset.shuffle(len(labels), seed=seed)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def split_validation(users, rng):
    validation_mask = np.zeros(len(users), dtype=bool)
    for user in np.unique(users):
        members = rng.permutation(np.flatnonzero(users == user))
        validation_mask[members[:VALIDATION_SECTIONS_PER_USER]] = True
    return ~validation_mask, validation_mask


def embed(encoder, data):
    vectors = encoder.predict(
        {'timing': data['timing'], 'keys': data['keys'].astype(np.int32)},
        batch_size=512,
        verbose=0,
    )
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def equal_error_rate(genuine, impostor):
    labels = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    scores = np.concatenate([genuine, impostor])
    false_positive, true_positive, _ = roc_curve(labels, scores)
    false_negative = 1 - true_positive
    best = np.argmin(np.abs(false_negative - false_positive))
    return float((false_positive[best] + false_negative[best]) / 2)


def evaluate_open_set(embeddings, users, enroll_size, repeats, rng):
    members = {user: np.flatnonzero(users == user) for user in np.unique(users)}
    eligible = [user for user, rows in members.items() if len(rows) > enroll_size]
    if len(eligible) < 2:
        return None

    accuracies, top5_accuracies, error_rates = [], [], []
    for _ in range(repeats):
        centroids, probes, probe_labels = [], [], []
        for position, user in enumerate(eligible):
            order = rng.permutation(members[user])
            enrolled, probe = order[:enroll_size], order[enroll_size:]
            centroid = embeddings[enrolled].mean(axis=0)
            centroids.append(centroid / np.linalg.norm(centroid))
            probes.append(embeddings[probe])
            probe_labels.extend([position] * len(probe))

        centroids = np.stack(centroids)
        probes = np.concatenate(probes)
        labels = np.asarray(probe_labels)
        scores = probes @ centroids.T
        rows = np.arange(len(labels))

        accuracies.append(float(np.mean(scores.argmax(axis=1) == labels)))
        top5 = np.argsort(-scores, axis=1)[:, :5]
        top5_accuracies.append(float(np.mean((top5 == labels[:, None]).any(axis=1))))
        impostor_mask = np.ones_like(scores, dtype=bool)
        impostor_mask[rows, labels] = False
        error_rates.append(equal_error_rate(scores[rows, labels], scores[impostor_mask]))

    return {
        'enroll_sections': enroll_size,
        'users': len(eligible),
        'top1_accuracy_mean': float(np.mean(accuracies)),
        'top1_accuracy_std': float(np.std(accuracies, ddof=1)) if repeats > 1 else 0.0,
        'top5_accuracy_mean': float(np.mean(top5_accuracies)),
        'eer_mean': float(np.mean(error_rates)),
        'eer_std': float(np.std(error_rates, ddof=1)) if repeats > 1 else 0.0,
    }


def load_datasets():
    train_path = os.path.join(DATA_DIR, 'train.npz')
    if not os.path.isfile(train_path):
        raise FileNotFoundError(f"Training data not found: '{train_path}'.")

    train = dict(np.load(train_path))
    eval_paths = sorted(glob.glob(os.path.join(DATA_DIR, 'eval_*.npz')))
    if not eval_paths:
        raise FileNotFoundError(f"No eval_*.npz files found in '{DATA_DIR}'.")

    evaluation_sets = {
        os.path.splitext(os.path.basename(path))[0]: dict(np.load(path))
        for path in eval_paths
    }
    return train, evaluation_sets


def make_training_datasets(train, rng):
    train_users = train['user']
    train_mask, validation_mask = split_validation(train_users, rng)
    train_dataset = make_dataset(
        train['timing'][train_mask], train['keys'][train_mask], train_users[train_mask],
        True, RANDOM_SEED,
    )
    validation_dataset = make_dataset(
        train['timing'][validation_mask], train['keys'][validation_mask],
        train_users[validation_mask], False, RANDOM_SEED,
    )
    return train_dataset, validation_dataset


def train_encoder(train, rng):
    class_count = int(train['user'].max()) + 1
    sequence_length, feature_count = train['timing'].shape[1:]
    print(f"Training sections: {len(train['user']):,} from {class_count:,} participants")

    train_dataset, validation_dataset = make_training_datasets(train, rng)

    encoder = build_encoder(sequence_length, feature_count)
    model = build_training_model(encoder, class_count)
    model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=validation_dataset,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
        ],
    )
    return encoder


def evaluate_dataset(encoder, eval_name, evaluation, rng):
    embeddings = embed(encoder, evaluation)
    median_keys = int(np.median((evaluation['keys'] > 0).sum(axis=1)))
    print(f"\nOpen-set evaluation '{eval_name}' (unseen participants, "
          f'median {median_keys} keystrokes per section):')

    results = []
    for enroll_size in ENROLL_SIZES:
        result = evaluate_open_set(embeddings, evaluation['user'], enroll_size, EVAL_REPEATS, rng)
        if result is None:
            continue
        result = {'eval_set': eval_name, 'median_keystrokes': median_keys, **result}
        results.append(result)
        print(
            f"  enroll {enroll_size} sections ({result['users']} users): "
            f"top-1 {result['top1_accuracy_mean'] * 100:.2f}% +/- {result['top1_accuracy_std'] * 100:.2f}, "
            f"top-5 {result['top5_accuracy_mean'] * 100:.2f}%, "
            f"EER {result['eer_mean'] * 100:.2f}% +/- {result['eer_std'] * 100:.2f}"
        )
    return results


def evaluate_all(encoder, evaluation_sets, rng):
    results = []
    for eval_name, evaluation in evaluation_sets.items():
        results.extend(evaluate_dataset(encoder, eval_name, evaluation, rng))
    if not results:
        raise ValueError('No evaluation results were produced.')
    return results


def save_results(results):
    results_path = os.path.join(DATA_DIR, 'open_set_results.csv')
    with open(results_path, 'w', newline='', encoding='utf-8') as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(os.path.join(DATA_DIR, 'open_set_results.json'), 'w', encoding='utf-8') as json_file:
        json.dump(results, json_file, indent=2)
    print(f"Results saved to '{results_path}'.")


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    train, evaluation_sets = load_datasets()
    encoder = train_encoder(train, rng)

    encoder_path = os.path.join(DATA_DIR, 'typing_encoder.keras')
    encoder.save(encoder_path)
    print(f"Encoder saved to '{encoder_path}'.")

    results = evaluate_all(encoder, evaluation_sets, rng)
    save_results(results)


if __name__ == '__main__':
    main()
