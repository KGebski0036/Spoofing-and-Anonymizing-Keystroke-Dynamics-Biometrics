import hashlib
from pathlib import Path

import joblib
import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_metadata_path(model_path):
    path = Path(model_path)
    name = path.stem
    if name.startswith('encoder_'):
        name = name[len('encoder_'):]
    return path.with_name(f'meta_{name}.joblib')


def scaler(meta):
    mean = np.asarray(meta['mean'])
    std = np.asarray(meta['std'])
    if (mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError('Scaler must contain three finite means and positive finite standard deviations.')
    return mean, std


def verify_dataset(meta, data_path):
    path = Path(data_path)
    expected = meta.get('dataset_sha256', {}).get(path.name)
    if expected is None:
        raise ValueError(f'No dataset fingerprint for {path.name}; regenerate the dataset and its metadata.')
    if file_sha256(path) != expected:
        raise ValueError(f'Dataset {path} does not match its metadata fingerprint.')


def load_model_metadata(model_path):
    path = model_metadata_path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Model metadata not found: {path}. Restore the original training metadata '
            'or retrain the model; the current dataset metadata cannot be substituted.'
        )
    meta = joblib.load(path)
    scaler(meta)
    if meta.get('model_sha256') != file_sha256(model_path):
        raise ValueError(f'Model {model_path} does not match its metadata fingerprint.')
    return meta


def model_sequence_length(model, metadata):
    shapes = {tensor.name.split(':')[0]: tuple(tensor.shape) for tensor in model.inputs}
    timing_shape = shapes.get('timing')
    keys_shape = shapes.get('keys')
    if (timing_shape is None or keys_shape is None or len(timing_shape) != 3
            or len(keys_shape) != 2 or timing_shape[2] != 3):
        raise ValueError('Model must have timing [N, L, 3] and keys [N, L] inputs.')
    length = timing_shape[1]
    if length is None or length <= 0 or keys_shape[1] != length:
        raise ValueError('Model timing and keys must have the same fixed positive sequence length.')
    if metadata.get('sequence_length') != length:
        raise ValueError(
            f'Model input length {length} does not match metadata length {metadata.get("sequence_length")}.'
        )
    return int(length)


def truncate_inputs(timing, keys, length):
    if timing.ndim != 3 or timing.shape[-1] != 3 or keys.shape != timing.shape[:2]:
        raise ValueError('Invalid timing or key tensor shape.')
    if type(length) is not int or length <= 0 or timing.shape[1] < length:
        raise ValueError(f'Dataset length {timing.shape[1]} cannot satisfy model length {length}.')
    return timing[:, :length, :], keys[:, :length]


def load_evaluation_data(data_path, data_metadata_path, model_path):
    from tensorflow import keras

    source = joblib.load(data_metadata_path)
    target = load_model_metadata(model_path)
    model = keras.models.load_model(model_path)
    length = model_sequence_length(model, target)
    verify_dataset(source, data_path)
    source_mean, source_std = scaler(source)
    target_mean, target_std = scaler(target)

    participant_ids = source.get('test_user_ids')
    if participant_ids is None or 'train_user_ids' not in target or 'val_user_ids' not in target:
        raise ValueError('Missing participant provenance in dataset or model metadata.')
    if set(participant_ids) & set(target['train_user_ids']):
        raise ValueError('Evaluation participants overlap with the model training participants.')
    if set(participant_ids) & set(target['val_user_ids']):
        raise ValueError('Evaluation participants overlap with the model validation participants.')

    with np.load(data_path, allow_pickle=False) as data:
        timing, keys, users = (data[name].copy() for name in ('timing', 'keys', 'user'))
    timing, keys = truncate_inputs(timing, keys, length)
    if users.shape != (len(timing),) or not np.isfinite(timing).all():
        raise ValueError('Invalid evaluation labels or timing values.')
    if (not np.issubdtype(users.dtype, np.integer) or np.any(users < 0)
            or np.any(users >= len(participant_ids))):
        raise ValueError('Evaluation labels do not match participant provenance.')

    timing = ((timing * source_std + source_mean - target_mean) / target_std).astype(np.float32)
    timing[keys == 0] = 0
    return timing, keys, users, target_mean, target_std
