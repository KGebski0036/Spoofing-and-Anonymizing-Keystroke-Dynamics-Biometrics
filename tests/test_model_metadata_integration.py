import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

from shared_logic.biometrics.model_metadata import file_sha256, model_metadata_path, model_sequence_length


ROOT = Path(__file__).resolve().parents[1]


def module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


class ModelMetadataIntegrationTests(unittest.TestCase):
    def test_fixed_models_accept_exactly_truncated_npz_inputs(self):
        train = module('embedding_length_test', 'verification_model/step2_train_model.py')
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / 'eval_val.npz'
            timing = np.ones((2, 100, 3), dtype=np.float32)
            keys = np.ones((2, 100), dtype=np.int16)
            np.savez(data_path, timing=timing, keys=keys, user=np.array([0, 1]))
            with patch.object(train, 'VALIDATION_DATA_PATH', data_path):
                for length in (60, 80, 100):
                    with self.subTest(length=length):
                        timing_input = tf.keras.Input(shape=(length, 3), name='timing')
                        keys_input = tf.keras.Input(shape=(length,), name='keys', dtype='int32')
                        embedded = tf.keras.layers.Embedding(257, 2)(keys_input)
                        output = tf.keras.layers.GlobalAveragePooling1D()(
                            tf.keras.layers.Concatenate()([timing_input, embedded])
                        )
                        model = tf.keras.Model([timing_input, keys_input], output)
                        self.assertEqual(model_sequence_length(model, {'sequence_length': length}), length)
                        loaded = train.load_evaluation_set('val', length)['eval_val']
                        self.assertEqual(loaded['timing'].shape, (2, length, 3))
                        self.assertEqual(loaded['keys'].shape, (2, length))
                        self.assertEqual(model({'timing': loaded['timing'], 'keys': loaded['keys']}).shape, (2, 5))
                        with self.assertRaisesRegex(ValueError, 'does not match metadata'):
                            model_sequence_length(model, {'sequence_length': length + 1})
                with self.assertRaisesRegex(ValueError, 'cannot satisfy'):
                    train.load_evaluation_set('val', 101)

    def test_sweep_refuses_to_replace_existing_override(self):
        sweep = module('sweep_existing_override_test', 'experiments/run_model_sweep.py')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'override.json'
            path.write_text('{"MAX_SECTION_LEN": 100}', encoding='utf-8')
            with patch.object(sweep, 'OVERRIDE_FILE', path), \
                 patch.object(sweep, 'build_combinations', return_value=[]), \
                 patch.object(sweep, 'load_registry', return_value={}):
                with self.assertRaises(FileExistsError):
                    sweep.main()
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'MAX_SECTION_LEN': 100})

    def test_sweep_archives_model_and_its_metadata_together(self):
        sweep = module('sweep_test', 'experiments/run_model_sweep.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / 'data' / 'processed_tensors'
            data_dir.mkdir(parents=True)
            configuration = {'MAX_SECTION_LEN': 60}
            config_id = sweep.hash_config(configuration)

            def produce_artifacts(path, *arguments):
                if path.name == 'step2_train_model.py':
                    self.assertEqual(arguments[0], '--output')
                    model_path = Path(arguments[1])
                    model_path.write_bytes(b'model')
                    model_metadata_path(model_path).write_bytes(b'metadata')
                    (data_dir / 'open_set_results.json').write_text('[{"top1": 1.0}]', encoding='utf-8')

            with patch.object(sweep, 'VERIFICATION_DIR', root / 'verification_model'), \
                 patch.object(sweep, 'EMBEDDING_DATA_DIR', data_dir), \
                  patch.object(sweep, 'MODEL_DIR', data_dir), \
                  patch.object(sweep, 'ANALYSIS_RESULTS_DIR', data_dir), \
                 patch.object(sweep, 'OVERRIDE_FILE', root / 'override.json'), \
                 patch.object(sweep, 'REGISTRY_FILE', root / 'registry.json'), \
                 patch.object(sweep, 'MASTER_RESULTS_CSV', root / 'results.csv'), \
                 patch.object(sweep, 'build_combinations', return_value=[configuration]), \
                 patch.object(sweep, 'run_subprocess', side_effect=produce_artifacts):
                sweep.main()
            self.assertEqual((data_dir / f'encoder_{config_id}.keras').read_bytes(), b'model')
            self.assertEqual((data_dir / f'meta_{config_id}.joblib').read_bytes(), b'metadata')
            self.assertEqual(json.loads((data_dir / f'config_{config_id}.json').read_text()), configuration)
            registry = json.loads((root / 'registry.json').read_text())
            self.assertEqual(registry[config_id]['status'], 'completed')

    def test_training_saves_metadata_with_the_encoder(self):
        train = module('embedding_train_test', 'verification_model/step2_train_model.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / 'train.npz'
            val_path = root / 'eval_val.npz'
            source_path = root / 'meta.joblib'
            model_path = root / 'typing_encoder.keras'
            train_path.write_bytes(b'train dataset')
            val_path.write_bytes(b'validation dataset')
            source = {
                'mean': np.array([1, 2, 3], dtype=np.float32),
                'std': np.array([2, 3, 4], dtype=np.float32),
                'train_user_ids': ['train'],
                'val_user_ids': ['val'],
                'test_user_ids': ['test'],
                'dataset_sha256': {
                    train_path.name: file_sha256(train_path),
                    val_path.name: file_sha256(val_path),
                },
            }
            joblib.dump(source, source_path)
            timing = tf.keras.Input(shape=(60, 3), name='timing')
            keys = tf.keras.Input(shape=(60,), name='keys', dtype='int32')
            embedding = tf.keras.layers.Embedding(257, 2)(keys)
            output = tf.keras.layers.GlobalAveragePooling1D()(
                tf.keras.layers.Concatenate()([timing, embedding])
            )
            encoder = tf.keras.Model([timing, keys], output)
            args = type('Args', (), {'split': 'val', 'encoder': None, 'output': model_path})()
            with patch.object(train, 'META_PATH', source_path), \
                 patch.object(train, 'EMBEDDING_DATA_DIR', root), \
                 patch.object(train, 'TRAIN_DATA_PATH', train_path), \
                 patch.object(train, 'VALIDATION_DATA_PATH', val_path), \
                 patch.object(train, 'parse_args', return_value=args), \
                 patch.object(train, 'load_evaluation_set', return_value={}), \
                 patch.object(train, 'load_train_data', return_value={'timing': np.zeros((1, 60, 3))}), \
                 patch.object(train, 'train_encoder', return_value=(encoder, {})), \
                 patch.object(train, 'evaluate_all', return_value=([], {})), \
                 patch.object(train, 'save_results'), patch.object(train, 'save_curves'):
                train.main()
            saved = joblib.load(model_metadata_path(model_path))
            self.assertEqual(saved['model_sha256'], file_sha256(model_path))
            self.assertEqual(saved['sequence_length'], 60)
            np.testing.assert_array_equal(saved['mean'], source['mean'])
            np.testing.assert_array_equal(saved['std'], source['std'])

    def test_real_model_pipeline_uses_matching_scaler(self):
        prepare = module('attack_prepare_test', 'spoofing_evaluation/prepare_hil_campaign.py')
        profile = module('attack_profile_test', 'spoofing_evaluation/build_attacker_profile.py')
        centroid = module('attack_centroid_test', 'verification_model/enroll_user.py')
        server = module('attack_server_test', 'verification_model/verification_server.py')
        offline = module('attack_offline_test', 'spoofing_evaluation/evaluate_offline_spoofing.py')
        online = module('attack_online_test', 'spoofing_evaluation/evaluate_hil_traces.py')

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / 'eval_test.npz'
            source_path = root / 'meta.joblib'
            model_path = root / 'encoder_example.keras'
            config_path = root / 'attack_config.json'
            profile_path = root / 'profile.json'
            centroid_path = root / 'centroid.npy'

            keys = np.zeros((225, 100), dtype=np.int16)
            keys[:, :70] = 66
            raw = np.log1p(np.array([80, 550, 140], dtype=np.float32))
            source_mean = np.array([3, 5, 2], dtype=np.float32)
            source_std = np.array([2, 3, 4], dtype=np.float32)
            timing = np.zeros((225, 100, 3), dtype=np.float32)
            timing[:, :70] = (raw - source_mean) / source_std
            np.savez(data_path, timing=timing, keys=keys, user=np.repeat(np.arange(25), 9))
            joblib.dump({
                'mean': source_mean, 'std': source_std,
                'test_user_ids': [f'test-{i}' for i in range(25)],
                'dataset_sha256': {data_path.name: file_sha256(data_path)},
            }, source_path)

            timing_input = tf.keras.Input(shape=(60, 3), name='timing')
            keys_input = tf.keras.Input(shape=(60,), name='keys', dtype='int32')
            key_embedding = tf.keras.layers.Embedding(257, 2)(keys_input)
            combined = tf.keras.layers.Concatenate()([timing_input, key_embedding])
            output = tf.keras.layers.GlobalAveragePooling1D()(combined)
            tf.keras.Model([timing_input, keys_input], output).save(model_path)
            joblib.dump({
                'mean': np.array([1, 2, 3], dtype=np.float32),
                'std': np.array([2, 2, 2], dtype=np.float32),
                'train_user_ids': ['training-user'],
                'val_user_ids': ['validation-user'],
                'sequence_length': 60,
                'model_sha256': file_sha256(model_path),
            }, model_metadata_path(model_path))

            with patch.object(prepare, 'TARGET_USERS_COUNT', 10), \
                 patch.object(prepare, 'META_PATH', source_path), \
                 patch.object(profile, 'META_PATH', source_path), \
                 patch.object(profile, 'EVALUATION_DATA_PATH', data_path), \
                 patch.object(centroid, 'META_PATH', source_path), \
                 patch.object(centroid, 'EVALUATION_DATA_PATH', data_path), \
                 patch.object(offline, 'META_PATH', source_path), \
                 patch.object(offline, 'EVALUATION_DATA_PATH', data_path):
                config = prepare.build_config(path=data_path, model_path=model_path)
                self.assertEqual(len(config['calibration_user_ids']), 15)
                self.assertEqual(config['max_section_len'], 60)
                config_path.write_text(json.dumps(config), encoding='utf-8')
                user = config['target_user_ids'][0]
                user_profile = profile.build_profile(user, model_path)
                profile_path.write_text(json.dumps(user_profile), encoding='utf-8')
                self.assertAlmostEqual(user_profile['holds'][0], 80, places=3)

                t, k, users = centroid.load_dataset(model_path)
                sections, section_keys = centroid.extract_user_sections(t, k, users, user)
                center = centroid.calculate_centroid(centroid.compute_embeddings(sections, section_keys, model_path))
                np.save(centroid_path, center)
                _, mean, std, _, dim, length = server.load_verifier(centroid_path, config_path, model_path)
                np.testing.assert_array_equal(mean, [1, 2, 3])
                np.testing.assert_array_equal(std, [2, 2, 2])
                self.assertEqual((dim, length), (5, 60))
                result = offline.evaluate(profile_path, 'a' * 70, 1, config_path=config_path, model_path=model_path)
                self.assertEqual(set(result['synthetic']), {'baseline', 'empirical'})
                self.assertTrue(np.isfinite(result['calibration_threshold']))
                trace_events = [
                    {'key': 66, 'press_ms': i * 200, 'release_ms': i * 200 + 80}
                    for i in range(10)
                ]
                sender_path, receiver_path = root / 'sender.json', root / 'receiver.json'
                sender_path.write_text(json.dumps({'trial_id': 'trial', 'events': trace_events}), encoding='utf-8')
                receiver_path.write_text(json.dumps({'trial_id': 'trial', 'events': trace_events, 'score': 0}), encoding='utf-8')
                config_path.write_text(json.dumps({**config, 'model_sha256': 'wrong'}), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Model does not match the attack manifest'):
                    online.evaluate_traces(sender_path, receiver_path, config_path, model_path, centroid_path)
                metadata = joblib.load(model_metadata_path(model_path))
                metadata['sequence_length'] = 80
                joblib.dump(metadata, model_metadata_path(model_path))
                with self.assertRaisesRegex(ValueError, 'does not match metadata'):
                    centroid.load_dataset(model_path)


if __name__ == '__main__':
    unittest.main()
