import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
from tensorflow import keras

from shared_logic.biometrics.model_metadata import (
    file_sha256,
    load_evaluation_data,
    load_model_metadata,
    model_metadata_path,
    verify_dataset,
)


class ModelMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / 'encoder_example.keras'
        self.model.write_bytes(b'model')
        self.data = self.root / 'eval_test.npz'
        self.source_path = self.root / 'meta.joblib'
        self.timing = np.zeros((2, 100, 3), dtype=np.float32)
        self.keys = np.zeros((2, 100), dtype=np.int16)
        self.keys[:, :70] = 66
        self.timing[:, :70] = [1, 2, 3]
        np.savez(self.data, timing=self.timing, keys=self.keys, user=np.array([0, 1]))
        self.source = {
            'mean': np.array([3, 5, 7], dtype=np.float32),
            'std': np.array([2, 3, 4], dtype=np.float32),
            'test_user_ids': ['test-a', 'test-b'],
            'dataset_sha256': {self.data.name: file_sha256(self.data)},
        }
        joblib.dump(self.source, self.source_path)
        self.target = {
            'mean': np.array([1, 2, 3], dtype=np.float32),
            'std': np.array([4, 5, 6], dtype=np.float32),
            'train_user_ids': ['train-a'],
            'val_user_ids': ['val-a'],
            'sequence_length': 60,
            'model_sha256': file_sha256(self.model),
        }
        joblib.dump(self.target, model_metadata_path(self.model))
        def fake_model(path):
            meta = joblib.load(model_metadata_path(path))
            length = meta['sequence_length']
            return SimpleNamespace(inputs=[
                SimpleNamespace(name='timing', shape=(None, length, 3)),
                SimpleNamespace(name='keys', shape=(None, length)),
            ])
        model_patch = patch.object(keras.models, 'load_model', side_effect=fake_model)
        model_patch.start()
        self.addCleanup(model_patch.stop)

    def test_scales_to_each_model_and_preserves_padding(self):
        for length in (60, 80, 100):
            with self.subTest(length=length):
                self.target['sequence_length'] = length
                joblib.dump(self.target, model_metadata_path(self.model))
                timing, keys, users, mean, std = load_evaluation_data(
                    self.data, self.source_path, self.model
                )
                self.assertEqual(timing.shape, (2, length, 3))
                np.testing.assert_array_equal(keys, self.keys[:, :length])
                expected = (self.timing[0, 0] * self.source['std'] + self.source['mean']
                            - self.target['mean']) / self.target['std']
                np.testing.assert_allclose(timing[0, 0], expected)
                self.assertTrue(np.all(timing[keys == 0] == 0))
                np.testing.assert_array_equal(users, [0, 1])
                np.testing.assert_array_equal(mean, self.target['mean'])
                np.testing.assert_array_equal(std, self.target['std'])

    def test_missing_model_metadata_is_not_replaced_by_global_metadata(self):
        model_metadata_path(self.model).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'original training metadata'):
            load_model_metadata(self.model)

    def test_distinct_models_select_distinct_scalers(self):
        other_model = self.root / 'encoder_other.keras'
        other_model.write_bytes(b'other model')
        other = dict(self.target)
        other['mean'] = np.array([4, 5, 6], dtype=np.float32)
        other['model_sha256'] = file_sha256(other_model)
        joblib.dump(other, model_metadata_path(other_model))
        first, _, _, first_mean, _ = load_evaluation_data(self.data, self.source_path, self.model)
        second, _, _, second_mean, _ = load_evaluation_data(self.data, self.source_path, other_model)
        self.assertFalse(np.array_equal(first_mean, second_mean))
        self.assertFalse(np.array_equal(first[:, :60], second[:, :60]))

    def test_changed_model_or_data_is_rejected(self):
        self.model.write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'Model .* fingerprint'):
            load_model_metadata(self.model)
        self.data.write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'Dataset .* fingerprint'):
            verify_dataset(self.source, self.data)

    def test_training_participant_leakage_is_rejected(self):
        self.target['train_user_ids'] = ['test-a']
        joblib.dump(self.target, model_metadata_path(self.model))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            load_evaluation_data(self.data, self.source_path, self.model)

    def test_validation_participant_leakage_is_rejected(self):
        self.target['val_user_ids'] = ['test-b']
        joblib.dump(self.target, model_metadata_path(self.model))
        with self.assertRaisesRegex(ValueError, 'validation participants'):
            load_evaluation_data(self.data, self.source_path, self.model)

    def test_short_dataset_is_rejected(self):
        self.target['sequence_length'] = 101
        joblib.dump(self.target, model_metadata_path(self.model))
        with self.assertRaisesRegex(ValueError, 'cannot satisfy'):
            load_evaluation_data(self.data, self.source_path, self.model)

    def test_missing_dataset_fingerprint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'No dataset fingerprint'):
            verify_dataset({}, self.data)


if __name__ == '__main__':
    unittest.main()
