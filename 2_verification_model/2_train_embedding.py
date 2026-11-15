import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import joblib
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from sklearn.metrics import auc, roc_curve
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Concatenate, Conv1D, Dense, Dropout, Embedding, Input, LayerNormalization,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import *
from shared_logic import MaskedPooling, CosineClassifier
from shared_logic.model_metadata import (
    file_sha256, load_model_metadata, model_metadata_path, model_sequence_length,
    scaler, truncate_inputs, verify_dataset,
)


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


FAR_GRID = np.logspace(-4, 0, 81)
CMC_RANKS = 10
THRESHOLD_POLICY = 'single global threshold over pooled genuine and impostor scores'
POOLING_NOTE = 'users with more probe sections weigh more in pooled metrics'


def weighted_metrics(scores, labels, weights):
    """Metrics where `weights` are per-user bootstrap multiplicities (all ones for the point estimate)."""
    rows = np.arange(len(labels))
    probe_weight = weights[labels]
    genuine = scores[rows, labels]

    gallery_scores = np.where(weights > 0, scores, -np.inf)
    ranks = (gallery_scores > genuine[:, None]).sum(axis=1)
    cmc = np.array([np.average(ranks < k, weights=probe_weight) for k in range(1, CMC_RANKS + 1)])

    pair_weight = probe_weight[:, None] * weights[None, :]
    pair_weight[rows, labels] = 0
    impostor_keep = pair_weight > 0
    genuine_keep = probe_weight > 0
    targets = np.concatenate([np.ones(genuine_keep.sum()), np.zeros(impostor_keep.sum())])
    pooled = np.concatenate([genuine[genuine_keep], scores[impostor_keep]])
    sample_weight = np.concatenate([probe_weight[genuine_keep], pair_weight[impostor_keep]])
    false_positive, true_positive, _ = roc_curve(targets, pooled, sample_weight=sample_weight)
    false_negative = 1 - true_positive

    best = np.argmin(np.abs(false_negative - false_positive))
    frr_at_far = lambda far: float(1 - true_positive[np.searchsorted(false_positive, far, side='right') - 1])
    scalars = {
        'top1': float(cmc[0]),
        'top5': float(cmc[4]),
        'top10': float(cmc[9]),
        'eer': float((false_positive[best] + false_negative[best]) / 2),
        'frr_at_far_1pct': frr_at_far(0.01),
        'frr_at_far_0_1pct': frr_at_far(0.001),
        'auc': float(auc(false_positive, true_positive)),
    }
    return scalars, 1 - np.interp(FAR_GRID, false_positive, true_positive), cmc


def draw_enrollment(embeddings, members, eligible, enroll_size, rng):
    centroids, probes, probe_labels = [], [], []
    for position, user in enumerate(eligible):
        order = rng.permutation(members[user])
        enrolled, probe = order[:enroll_size], order[enroll_size:]
        centroid = embeddings[enrolled].mean(axis=0)
        centroids.append(centroid / np.linalg.norm(centroid))
        probes.append(embeddings[probe])
        probe_labels.extend([position] * len(probe))
    return np.concatenate(probes) @ np.stack(centroids).T, np.asarray(probe_labels)


def evaluate_open_set(embeddings, users, enroll_size, repeats, rng):
    members = {user: np.flatnonzero(users == user) for user in np.unique(users)}
    eligible = [user for user, rows in members.items() if len(rows) > enroll_size]
    user_count = len(eligible)
    if user_count < 2:
        return None

    draws = [draw_enrollment(embeddings, members, eligible, enroll_size, rng) for _ in range(repeats)]
    point = [weighted_metrics(scores, labels, np.ones(user_count)) for scores, labels in draws]

    # Each replicate resamples users with replacement and reuses one enrollment draw.
    boot = []
    for replicate in range(BOOTSTRAP_SAMPLES):
        weights = np.bincount(rng.integers(0, user_count, user_count), minlength=user_count).astype(float)
        scores, labels = draws[replicate % repeats]
        boot.append(weighted_metrics(scores, labels, weights))

    low, high = 100 * (1 - CONFIDENCE_LEVEL) / 2, 100 * (1 + CONFIDENCE_LEVEL) / 2
    result = {
        'enroll_sections': enroll_size,
        'users': user_count,
        'chance_top1': 1 / user_count,
        'chance_top5': min(5, user_count) / user_count,
        'chance_top10': min(10, user_count) / user_count,
        'enroll_repeats': repeats,
        'bootstrap_samples': BOOTSTRAP_SAMPLES,
        'confidence_level': CONFIDENCE_LEVEL,
        'threshold_policy': THRESHOLD_POLICY,
        'pooling_note': POOLING_NOTE,
    }
    for name in point[0][0]:
        replicates = np.array([run[0][name] for run in boot])
        result[f'{name}_mean'] = float(np.mean([run[0][name] for run in point]))
        result[f'{name}_boot_std'] = float(replicates.std(ddof=1))
        result[f'{name}_ci_low'] = float(np.percentile(replicates, low))
        result[f'{name}_ci_high'] = float(np.percentile(replicates, high))

    frr_boot = np.array([run[1] for run in boot])
    cmc_boot = np.array([run[2] for run in boot])
    curves = {
        'far_grid': FAR_GRID.tolist(),
        'frr_mean': np.mean([run[1] for run in point], axis=0).tolist(),
        'frr_ci_low': np.percentile(frr_boot, low, axis=0).tolist(),
        'frr_ci_high': np.percentile(frr_boot, high, axis=0).tolist(),
        'cmc_mean': np.mean([run[2] for run in point], axis=0).tolist(),
        'cmc_ci_low': np.percentile(cmc_boot, low, axis=0).tolist(),
        'cmc_ci_high': np.percentile(cmc_boot, high, axis=0).tolist(),
    }
    return result, curves


def load_train_data():
    train_path = TRAIN_DATA_PATH
    if not os.path.isfile(train_path):
        raise FileNotFoundError(f"Training data not found: '{train_path}'.")
    return dict(np.load(train_path))


def load_evaluation_set(split, sequence_length):
    path = {'val': VALIDATION_DATA_PATH, 'test': EVALUATION_DATA_PATH}[split]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Evaluation data not found: '{path}'.")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data['timing'], data['keys'] = truncate_inputs(data['timing'], data['keys'], sequence_length)
    return {f'eval_{split}': data}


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
    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=validation_dataset,
        callbacks=[
            EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
        ],
    )
    best_epoch = int(np.argmin(history.history['val_loss']))
    training_info = {
        'epochs_trained': len(history.history['val_loss']),
        'best_val_loss': float(history.history['val_loss'][best_epoch]),
        'best_val_accuracy': float(history.history['val_sparse_categorical_accuracy'][best_epoch]),
        'encoder_params': int(encoder.count_params()),
        'train_sections': int(len(train['user'])),
        'train_users': class_count,
    }
    return encoder, training_info


def evaluate_dataset(encoder, eval_name, evaluation):
    embeddings = embed(encoder, evaluation)
    median_keys = int(np.median((evaluation['keys'] > 0).sum(axis=1)))
    print(f"\nOpen-set evaluation '{eval_name}' (unseen participants, "
          f'median {median_keys} keystrokes per section):')

    results, curves = [], {}
    for enroll_size in ENROLL_SIZES_TO_TEST:
        rng = np.random.default_rng([RANDOM_SEED + 1, enroll_size])
        outcome = evaluate_open_set(embeddings, evaluation['user'], enroll_size, EVAL_REPEATS, rng)
        if outcome is None:
            continue
        result, enroll_curves = outcome
        result = {'eval_set': eval_name, 'median_keystrokes': median_keys, **result}
        results.append(result)
        curves[f'{eval_name}/enroll_{enroll_size}'] = enroll_curves
        ci = lambda name: (f"{result[f'{name}_mean'] * 100:.2f}% "
                           f"[{result[f'{name}_ci_low'] * 100:.2f}, {result[f'{name}_ci_high'] * 100:.2f}]")
        print(
            f"  enroll {enroll_size} sections ({result['users']} users, "
            f"chance top-1 {result['chance_top1'] * 100:.2f}%, top-5 {result['chance_top5'] * 100:.2f}%): "
            f"top-1 {ci('top1')}, top-5 {ci('top5')}, EER {ci('eer')}, "
            f"FRR@FAR1% {ci('frr_at_far_1pct')}"
        )
    return results, curves


def evaluate_all(encoder, evaluation_sets):
    results, curves = [], {}
    for eval_name, evaluation in evaluation_sets.items():
        eval_results, eval_curves = evaluate_dataset(encoder, eval_name, evaluation)
        results.extend(eval_results)
        curves.update(eval_curves)
    if not results:
        raise ValueError('No evaluation results were produced.')
    return results, curves


def save_curves(curves, suffix):
    with open(os.path.join(EMBEDDING_DATA_DIR, f'open_set_curves{suffix}.json'), 'w', encoding='utf-8') as curves_file:
        json.dump(curves, curves_file)


def save_results(results, suffix):
    results_path = os.path.join(EMBEDDING_DATA_DIR, f'open_set_results{suffix}.csv')
    with open(results_path, 'w', newline='', encoding='utf-8') as results_file:
        writer = csv.DictWriter(results_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(os.path.join(EMBEDDING_DATA_DIR, f'open_set_results{suffix}.json'), 'w', encoding='utf-8') as json_file:
        json.dump(results, json_file, indent=2)
    print(f"Results saved to '{results_path}'.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('val', 'test'), default='val',
                        help='Evaluation users; use test only for the final report.')
    parser.add_argument('--encoder', type=Path, default=None,
                        help='Evaluate this saved encoder instead of training a new one.')
    parser.add_argument('--output', type=Path, help='Path to save the newly trained encoder.')
    args = parser.parse_args()
    if args.encoder is None and args.output is None:
        parser.error('--output is required when training a new encoder.')
    if args.encoder is not None and args.output is not None:
        parser.error('--output cannot be used with --encoder.')
    return args


def prepare_data_for_encoder(encoder_path):
    """Rebuild train/val/test arrays with the hyperparameters the encoder was trained with."""
    config_path = encoder_path.parent / f"config_{encoder_path.stem.removeprefix('encoder_')}.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config for '{encoder_path.name}' not found: '{config_path}'.")
    config = json.loads(config_path.read_text(encoding='utf-8'))

    override_path = OVERRIDE_FILE
    with override_path.open('x', encoding='utf-8') as file:
        json.dump(config, file)
    try:
        subprocess.run([sys.executable, str(VERIFICATION_DIR / '1_prepare_embedding_data.py')], check=True)
    finally:
        override_path.unlink(missing_ok=True)
    return config


def main():
    args = parse_args()
    suffix = '' if args.split == 'val' else '_test'
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    if args.encoder is None:
        meta = joblib.load(META_PATH)
        scaler(meta)
        verify_dataset(meta, TRAIN_DATA_PATH)
        verify_dataset(meta, VALIDATION_DATA_PATH if args.split == 'val' else EVALUATION_DATA_PATH)
        train_data = load_train_data()
        evaluation_sets = load_evaluation_set(args.split, train_data['timing'].shape[1])
        rng = np.random.default_rng(RANDOM_SEED)
        encoder, training_info = train_encoder(train_data, rng)
        encoder.save(args.output)
        meta['model_sha256'] = file_sha256(args.output)
        meta['sequence_length'] = int(encoder.input_shape[0][1])
        joblib.dump(meta, model_metadata_path(args.output))
        print(f"Encoder saved to '{args.output}'.")
    else:
        original_meta = load_model_metadata(args.encoder)
        encoder = tf.keras.models.load_model(args.encoder)
        sequence_length = model_sequence_length(encoder, original_meta)
        config = prepare_data_for_encoder(args.encoder)
        regenerated_meta = joblib.load(META_PATH)
        original_mean, original_std = scaler(original_meta)
        current_mean, current_std = scaler(regenerated_meta)
        if (not np.array_equal(original_mean, current_mean)
                or not np.array_equal(original_std, current_std)
                or any(original_meta[key] != regenerated_meta[key]
                       for key in ('train_user_ids', 'val_user_ids', 'test_user_ids'))):
            raise ValueError('Regenerated data does not reproduce the saved model scaler and participants.')
        evaluation_path = VALIDATION_DATA_PATH if args.split == 'val' else EVALUATION_DATA_PATH
        verify_dataset(original_meta, evaluation_path)
        evaluation_sets = load_evaluation_set(args.split, sequence_length)
        training_info = {'encoder_file': args.encoder.name, **config}

    results, curves = evaluate_all(encoder, evaluation_sets)
    results = [{**training_info, **result} for result in results]
    save_results(results, suffix)
    save_curves(curves, suffix)


if __name__ == '__main__':
    main()
