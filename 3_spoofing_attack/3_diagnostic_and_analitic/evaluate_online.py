import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import *
from shared_logic.model_metadata import load_model_metadata, model_sequence_length, scaler
from shared_logic.template_protection import protect_embedding

def verifier_module():
    spec = importlib.util.spec_from_file_location('experiment_verifier', VERIFIER_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        raise ValueError('Cannot summarize an empty set.')
    rng = np.random.default_rng(42)
    bootstrap_medians = np.median(rng.choice(values, size=(1000, len(values)), replace=True), axis=1)
    return {
        'count': len(values), 'min': float(np.min(values)),
        'p05': float(np.percentile(values, 5)), 'median': float(np.median(values)),
        'p95': float(np.percentile(values, 95)), 'max': float(np.max(values)),
        'median_bootstrap_95': np.percentile(bootstrap_medians, [2.5, 97.5]).tolist()
    }


def timing_summary(events):
    press = np.array([event['press_ms'] for event in events])
    release = np.array([event['release_ms'] for event in events])
    flights = press[1:] - release[:-1]
    return {
        'hold_ms': summary(release - press),
        'flight_ms': summary(flights),
        'press_to_press_ms': summary(np.diff(press)),
        'overlap_fraction': float(np.mean(flights < 0)),
        'nonpositive_flight_fraction': float(np.mean(flights <= 0.001)),
        'hold_at_200ms_fraction': float(np.mean(np.isclose(release - press, 200, atol=.001))),
    }


def embed(model, timing, keys, embedding_dim=None):
    result = model({'timing': timing, 'keys': keys.astype(np.int32)}, training=False).numpy()
    norms = np.linalg.norm(result, axis=1)
    expected_dim = embedding_dim or model.output_shape[-1]
    
    if result.ndim != 2 or result.shape[1] != expected_dim or np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError(f'Encoder returned invalid embeddings (expected [N, {expected_dim}]).')
    return result / norms[:, None], result


def evaluate_traces(sender_path, receiver_path, config_path, model_path, centroid_path, salt=None):
    sender = json.loads(sender_path.read_text(encoding='utf-8'))
    receiver = json.loads(receiver_path.read_text(encoding='utf-8'))
    config = json.loads(config_path.read_text(encoding='utf-8'))
    
    max_len = config['max_section_len']
    embedding_dim = config['embedding_dim']
    
    if sender['trial_id'] != receiver['trial_id']:
        raise ValueError('Sender and receiver trial IDs differ.')
        
    intended = sender['events'][:max_len]
    captured = receiver['events'][:max_len]
    
    if [event['key'] for event in intended] != [event['key'] for event in captured]:
        mismatch = next((index for index, (a, b) in enumerate(zip(intended, captured))
                         if a['key'] != b['key']), min(len(intended), len(captured)))
        raise ValueError(f'Captured sequence differs at index {mismatch}; '
                         f'intended {len(intended)} events, captured {len(captured)}.')
                         
    if len(intended) < 10:
        raise ValueError('At least 10 events are required for verification.')
        
    verifier = verifier_module()
    metadata = load_model_metadata(model_path)
    mean, std = scaler(metadata)
    model = tf.keras.models.load_model(model_path)
    verifier.load_model_metadata(model, config_path, model_path)
    if model_sequence_length(model, metadata) != max_len:
        raise ValueError('Model input length does not match attack configuration.')
    centroid = np.load(centroid_path)
    
    scores = []
    for events in (intended, captured):
        tuples = [(event['press_ms'] / 1000, event['release_ms'] / 1000, event['key']) for event in events]
        
        if 'max_section_len' in verifier.prepare_input.__code__.co_varnames:
            x, k = verifier.prepare_input(tuples, mean, std, max_section_len=max_len)
        else:
            x, k = verifier.prepare_input(tuples, mean, std)
            
        vector, _ = embed(model, x, k, embedding_dim=embedding_dim)
        protected = protect_embedding(vector[0], salt)
        scores.append(float(protected @ centroid))
        
    if not np.isclose(scores[1], receiver['score'], atol=1e-5):
        raise ValueError('Receiver trace score does not match the current model and capture.')
        
    origin_intended = intended[0]['press_ms']
    origin_captured = captured[0]['press_ms']
    
    press_errors = [(b['press_ms'] - origin_captured) - (a['press_ms'] - origin_intended)
                    for a, b in zip(intended, captured)]
    hold_errors = [(b['release_ms'] - b['press_ms']) - (a['release_ms'] - a['press_ms'])
                   for a, b in zip(intended, captured)]
                   
    writes = sender.get('writes')
    if not writes:
        raise ValueError('Sender trace has no HID write timestamps.')
        
    write_lateness = [entry['before_ms'] - entry['planned_ms'] for entry in writes]
    write_duration = [entry['after_ms'] - entry['before_ms'] for entry in writes]
    
    return {
        'trial_id': sender['trial_id'], 
        'mode': sender.get('mode'), 
        'seed': sender.get('seed'),
        'matched_events': len(intended),
        'relative_press_error_ms': summary(press_errors), 
        'hold_error_ms': summary(hold_errors),
        'sender_write_lateness_ms': summary(write_lateness),
        'sender_write_duration_ms': summary(write_duration),
        'intended_timing': timing_summary(intended), 
        'captured_timing': timing_summary(captured),
        'intended_score': scores[0], 
        'captured_score': scores[1],
        'score_delta': scores[1] - scores[0],
        'note': 'Clock origins aligned to first press; cross-machine absolute latency is not measured.'
    }


def save_json(path, value):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)

def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate and compare hardware traces from a physical attack.')
    parser.add_argument('--sender', type=Path, required=True, help='Sender trace JSON file from Raspberry Pi.')
    parser.add_argument('--receiver', type=Path, required=True, help='Receiver trace JSON file from Windows Host.')
    parser.add_argument('--config', type=Path, required=True, help='Path to the attack configuration JSON.')
    parser.add_argument('--model', type=Path, required=True, help='Path to the specific Keras model used in trial.')
    parser.add_argument('--centroid', type=Path, required=True, help='Path to the target user centroid.')
    parser.add_argument('--output', type=Path, help='Where to save the detailed comparison report.')
    parser.add_argument('--salt', type=str, default=None,
                        help='Optional per-user secret salt matching the target centroid.')
    return parser.parse_args()

def main():
    args = parse_arguments()
    result = evaluate_traces(
        args.sender, args.receiver,
        config_path=args.config,
        model_path=args.model,
        centroid_path=args.centroid,
        salt=args.salt,
    )
    
    if args.output:
        save_json(args.output, result)
        # print(f'Online trace evaluation saved to {args.output}')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()