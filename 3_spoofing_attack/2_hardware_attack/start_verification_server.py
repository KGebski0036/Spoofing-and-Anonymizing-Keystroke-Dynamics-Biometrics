import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared_logic import MaskedPooling, timing_features
from shared_logic.model_metadata import file_sha256, load_model_metadata as load_scaler_metadata, model_metadata_path, model_sequence_length, scaler

from settings import *

SPECIAL_KEYS = {
    'backspace': 8, 'tab': 9, 'enter': 13,
    'shift': 16, 'shift_l': 16, 'shift_r': 16,
    'ctrl': 17, 'ctrl_l': 17, 'ctrl_r': 17,
    'alt': 18, 'alt_l': 18, 'alt_r': 18, 'alt_gr': 18,
    'pause': 19, 'caps_lock': 20, 'esc': 27, 'space': 32,
    'page_up': 33, 'page_down': 34, 'end': 35, 'home': 36,
    'left': 37, 'up': 38, 'right': 39, 'down': 40,
    'insert': 45, 'delete': 46,
    'cmd': 91, 'cmd_l': 91, 'cmd_r': 92, 'menu': 93,
    'num_lock': 144, 'scroll_lock': 145,
}
PUNCTUATION_KEYS = {
    ';': 186, ':': 186, '=': 187, '+': 187, ',': 188, '<': 188,
    '-': 189, '_': 189, '.': 190, '>': 190, '/': 191, '?': 191,
    '`': 192, '~': 192, '[': 219, '{': 219, '\\': 220, '|': 220,
    ']': 221, '}': 221, "'": 222, '"': 222,
}
SHIFTED_DIGITS = ')!@#$%^&*('


def dataset_key(key):
    """Map a pynput key to the dataset's browser keyCode plus one."""
    name = getattr(key, 'name', None)
    if name in SPECIAL_KEYS:
        return SPECIAL_KEYS[name] + 1
    if name and len(name) > 1 and name[0] == 'f' and name[1:].isdigit():
        number = int(name[1:])
        if 1 <= number <= 24:
            return 111 + number + 1

    char = getattr(key, 'char', None)
    if isinstance(char, str) and len(char) == 1:
        if 'a' <= char <= 'z' or 'A' <= char <= 'Z':
            return ord(char.upper()) + 1
        if '0' <= char <= '9':
            return ord(char) + 1
        if char == ' ':
            return 33
        if char in SHIFTED_DIGITS:
            return ord('0') + SHIFTED_DIGITS.index(char) + 1
        if char in PUNCTUATION_KEYS:
            return PUNCTUATION_KEYS[char] + 1
    return None


class EventCapture:
    def __init__(self, max_section_len=MAX_SECTION_LEN):
        self.max_section_len = max_section_len
        self.pressed = {}
        self.events = []
        self.accepted = 0
        self.complete = threading.Event()

    def on_press(self, key):
        timestamp = time.perf_counter()
        if self.accepted < self.max_section_len:
            mapped_key = dataset_key(key)
            if mapped_key is None:
                return
            identity = getattr(key, 'name', None) or mapped_key
            if identity in self.pressed:
                return
            self.pressed[identity] = (timestamp, mapped_key)
            self.accepted += 1

    def on_release(self, key):
        timestamp = time.perf_counter()
        name = getattr(key, 'name', None)
        identity = name if name else dataset_key(key)
        if identity is None:
            return
        if identity in self.pressed:
            press, mapped_key = self.pressed.pop(identity)
            self.events.append((press, timestamp, mapped_key))
        if self.accepted == self.max_section_len and not self.pressed:
            self.complete.set()
            return False


def prepare_input(events, mean, std, max_section_len=MAX_SECTION_LEN):
    ordered = sorted(events, key=lambda event: event[0])[:max_section_len]
    if len(ordered) < MIN_SECTION_KEYSTROKES:
        raise ValueError(f"Captured {len(ordered)} complete events; at least {MIN_SECTION_KEYSTROKES} are required.")
    press, release, keys = map(np.asarray, zip(*ordered))
    origin = press[0]
    log_timing = timing_features((press - origin) * 1000, (release - origin) * 1000)
    timing = np.zeros((1, max_section_len, 3), dtype=np.float32)
    key_input = np.zeros((1, max_section_len), dtype=np.int32)
    timing[0, :len(ordered)] = (log_timing - mean) / std
    key_input[0, :len(ordered)] = keys
    return timing, key_input


def receive_exact(conn, expected):
    received = bytearray()
    while len(received) < len(expected):
        chunk = conn.recv(len(expected) - len(received))
        if not chunk:
            raise ConnectionError(f"Connection closed before {expected!r}.")
        received.extend(chunk)
    if received != expected:
        raise ValueError(f"Expected {expected!r}, received {bytes(received)!r}.")


def capture_events(conn, listener_factory, max_section_len=MAX_SECTION_LEN, capture_timeout=30):
    receive_exact(conn, b'START_TEST')
    capture = EventCapture(max_section_len=max_section_len)
    with listener_factory(on_press=capture.on_press, on_release=capture.on_release) as listener:
        listener.wait()
        conn.sendall(b'ACK')
        try:
            receive_exact(conn, b'END_TEST')
        except socket.timeout:
            raise TimeoutError("Timeout no END_TEST signal received.")
        if not capture.complete.wait(timeout=capture_timeout):
            raise TimeoutError(
                f"Timeout sprzętowy klawiatury: Zarejestrowano tylko {capture.accepted}/{max_section_len} uderzeń."
            )
        listener.stop()
        listener.join()
    if capture.pressed:
        end_timestamp = time.perf_counter()
        print(f"WARNING: {len(capture.pressed)} captured keys were not released. Auto-closing them.")
        for identity, (press, mapped_key) in capture.pressed.items():
            capture.events.append((press, end_timestamp, mapped_key))
        capture.pressed.clear()
    return capture.events


def parse_arguments():
    parser = argparse.ArgumentParser(description='Verify captured typing against the enrolled centroid.')
    parser.add_argument('--trace', type=Path, help='Opt-in sensitive event trace; file must not already exist.')
    parser.add_argument('--trial-id', help='Identifier matching the sender trial.')
    parser.add_argument('--user', type=int, default=0)
    parser.add_argument('--centroid', type=Path, default=CENTROID_PATH)
    parser.add_argument('--config', type=Path, help='Path to model configuration JSON.')
    parser.add_argument('--model', type=Path, default=ENCODER_PATH, help='Path to trained encoder Keras model.')
    parser.add_argument('--result', type=Path, help='Write a private per-trial result.')
    parser.add_argument('--expected-keys-stdin', action='store_true',
                        help='Read expected dataset key IDs as JSON from standard input.')
    args = parser.parse_args()
    if (args.trace or args.result) and not args.trial_id:
        parser.error('--trace and --result require --trial-id')
    if args.trace and args.trace.exists():
        raise FileExistsError(f'Trace already exists: {args.trace}')
    if args.result and args.result.exists():
        raise FileExistsError(f'Result already exists: {args.result}')
    return parser, args

def load_model_metadata(model, config_path=None, model_path=ENCODER_PATH):
    config = {}
    
    if config_path and Path(config_path).is_file():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if 'model_sha256' in config:
            if config['model_sha256'] != file_sha256(model_path):
                raise ValueError('Model does not match the attack manifest.')
            if config['model_metadata_sha256'] != file_sha256(model_metadata_path(model_path)):
                raise ValueError('Model metadata does not match the attack manifest.')
    else:
        candidate = Path(model_path).parent / Path(model_path).name.replace('encoder_', 'config_').replace('.keras', '.json')
        if candidate.is_file():
            with open(candidate, 'r', encoding='utf-8') as f:
                config = json.load(f)

    embedding_dim = int(model.output_shape[-1])
    
    timing_shape = getattr(model, 'input_shape', None)
    if isinstance(timing_shape, dict) and 'timing' in timing_shape:
        model_len = timing_shape['timing'][1]
    elif isinstance(timing_shape, list) and len(timing_shape) > 0:
        model_len = timing_shape[0][1]
    else:
        model_len = None
    
    config_embedding_dim = config.get('EMBEDDING_DIM') or config.get('embedding_dim')
    config_model_len = config.get('MAX_SECTION_LEN') or config.get('max_section_len')

    if config_embedding_dim is not None and int(config_embedding_dim) != embedding_dim:
        raise ValueError(
            f"Konflikt architektoniczny: Manifest ataku podaje wymiar {config_embedding_dim}D, "
            f"ale wczytany model w Kerasie ({Path(model_path).name}) produkuje wektory o rozmiarze {embedding_dim}D."
        )
        
    if model_len is not None and config_model_len is not None and int(config_model_len) != model_len:
        raise ValueError(
            f"Konflikt architektoniczny: Manifest ataku deklaruje długość okna {config_model_len}, "
            f"ale warstwa wejściowa modelu wymaga dokładnie {model_len} zdarzeń."
        )

    
    if model_len is not None:
        max_section_len = int(model_len)
    elif config_model_len is not None:
        max_section_len = int(config_model_len)
    else:
        max_section_len = MAX_SECTION_LEN

    return embedding_dim, max_section_len

def load_verifier(centroid_path, config_path=None, model_path=ENCODER_PATH):
    meta = load_scaler_metadata(model_path)
    mean, std = scaler(meta)
    model = tf.keras.models.load_model(model_path)
    
    embedding_dim, max_section_len = load_model_metadata(model, config_path, model_path)
    if model_sequence_length(model, meta) != max_section_len:
        raise ValueError('Model input length does not match its configuration.')
    
    centroid = np.load(centroid_path)
    if (centroid.shape != (embedding_dim,) or not np.isfinite(centroid).all()
            or not np.isclose(np.linalg.norm(centroid), 1, atol=1e-4)):
        raise ValueError(f'Centroid must be a finite, normalized {embedding_dim}-dimensional vector (got shape {centroid.shape}).')
        
    return model, mean, std, centroid, embedding_dim, max_section_len

def capture_typing_events(max_section_len=MAX_SECTION_LEN):
    from pynput import keyboard

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("0.0.0.0", HOST_PORT))
        server.listen(1)
        server.settimeout(SOCKET_TIMEOUT)
        print("SERVER_READY", flush=True)
        conn, _ = server.accept()
        with conn:
            conn.settimeout(SOCKET_TIMEOUT)
            return capture_events(conn, keyboard.Listener, max_section_len=max_section_len)


def score_typing_events(events, expected_keys, mean, std, model, centroid, max_section_len=MAX_SECTION_LEN):
    timing, keys = prepare_input(events, mean, std, max_section_len=max_section_len)
    count = int(np.count_nonzero(keys[0]))
    if expected_keys is not None and keys[0, :count].tolist() != expected_keys:
        raise ValueError(f'Captured key sequence differs from the expected sequence ({count} events).')
    embedding = model.predict({'timing': timing, 'keys': keys}, verbose=0)[0]
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The probe embedding cannot be L2-normalized.")
    similarity = np.dot(embedding / norm, centroid)
    if not np.isfinite(similarity):
        raise ValueError("Similarity is not finite; check the centroid and model.")
    return similarity, count


def write_private_json(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def write_trial_outputs(args, events, similarity, count):
    if args.trace:
        ordered = sorted(events, key=lambda event: event[0])
        origin = ordered[0][0]
        payload = {
            'trial_id': args.trial_id,
            'score': float(similarity),
            'target_user_id': args.user,
            'events': [
                {'key': int(key), 'press_ms': (press - origin) * 1000,
                 'release_ms': (release - origin) * 1000}
                for press, release, key in ordered
            ],
        }
        write_private_json(args.trace, payload)
    if args.result:
        payload = {'trial_id': args.trial_id, 'target_user_id': args.user,
                   'score': float(similarity), 'event_count': count}
        write_private_json(args.result, payload)


def main():
    parser, args = parse_arguments()
    model, mean, std, centroid, embedding_dim, max_section_len = load_verifier(
        args.centroid, config_path=args.config, model_path=args.model
    )
    
    expected_keys = None
    if args.expected_keys_stdin:
        expected_keys = json.load(sys.stdin)
        if (not isinstance(expected_keys, list) or not MIN_SECTION_KEYSTROKES <= len(expected_keys) <= max_section_len
                or any(type(key) is not int or not 1 <= key <= 255 for key in expected_keys)):
            parser.error(f'Expected keys must be a JSON list of {MIN_SECTION_KEYSTROKES} to {max_section_len} key IDs.')

    events = capture_typing_events(max_section_len=max_section_len)
    similarity, count = score_typing_events(
        events, expected_keys, mean, std, model, centroid, max_section_len=max_section_len
    )
    write_trial_outputs(args, events, similarity, count)
    print("SIMILARITY_SCORE:", similarity)


if __name__ == '__main__':
    main()
