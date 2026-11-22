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
from shared_logic.hitm_protocol import (
    DEFAULT_CONTROL_PORT,
    DEFAULT_DELTA_MAX_MS,
    DeviceRegistry,
    FIFOUnmasker,
    HitMSessionManager,
)
from shared_logic.model_metadata import (
    file_sha256,
    load_model_metadata as load_scaler_metadata,
    model_metadata_path,
    model_sequence_length,
    scaler,
)
from shared_logic.template_protection import protect_embedding
from settings import *

# ==============================================================================
# STAŁE KONFIGURACYJNE ETAPU 3 (HitM)
# ==============================================================================
DEFAULT_DEVICE_REGISTRY = DEVICE_REGISTRY_PATH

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


def resolve_trace_path(trace_path: Path | None) -> Path | None:
    """
    Dla prostych nazw względnych (np. 'live_trace_01.json', parent == Path('.'))
    kieruje zapis do PUF_RESULTS_DIR. Ścieżki absolutne i wielosegmentowe pozostawia bez zmian.
    """
    if trace_path is None:
        return None
    trace_path = Path(trace_path)
    if not trace_path.is_absolute() and trace_path.parent == Path('.'):
        return PUF_RESULTS_DIR / trace_path.name
    return trace_path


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
    """
    Przechwytuje zdarzenia press/release w kolejności chronologicznej.
    Jeśli aktywny jest FIFOUnmasker (Etap 3), odmaskowuje każdy surowy
    znacznik czasu (t_k = t'_k - delta_{w,k}) przed sparowaniem zdarzeń.
    """

    def __init__(self, max_section_len=MAX_SECTION_LEN, unmasker: FIFOUnmasker | None = None):
        self.max_section_len = max_section_len
        self.unmasker = unmasker
        self.pressed = {}
        self.events = []         # Zdarzenia odmaskowane (lub surowe w trybie bez HitM)
        self.masked_events = []  # Surowe zdarzenia przed odmaskowaniem (do ewaluacji IPR/FNMR)
        self.accepted = 0
        self.complete = threading.Event()

    def on_press(self, key):
        timestamp_masked = time.perf_counter()
        if self.accepted < self.max_section_len:
            mapped_key = dataset_key(key)
            if mapped_key is None:
                return
            identity = getattr(key, 'name', None) or mapped_key
            if identity in self.pressed:
                # Ignoruje programową autorepetycję systemu Windows
                return
            if self.unmasker is not None:
                timestamp_unmasked, _, _ = self.unmasker.unmask_event_timestamp(timestamp_masked)
            else:
                timestamp_unmasked = timestamp_masked
            self.pressed[identity] = (timestamp_unmasked, timestamp_masked, mapped_key)
            self.accepted += 1

    def on_release(self, key):
        timestamp_masked = time.perf_counter()
        name = getattr(key, 'name', None)
        identity = name if name else dataset_key(key)
        if identity is None:
            return
        if identity in self.pressed:
            press_unmasked, press_masked, mapped_key = self.pressed.pop(identity)
            if self.unmasker is not None:
                release_unmasked, _, _ = self.unmasker.unmask_event_timestamp(timestamp_masked)
                if release_unmasked < press_unmasked:
                    # Korekta rzadkich submilisekundowych inwersji wywołanych jitterem USB
                    release_unmasked = press_unmasked
                    self.unmasker.record_clamped_inversion()
            else:
                release_unmasked = timestamp_masked
            self.events.append((press_unmasked, release_unmasked, mapped_key))
            self.masked_events.append((press_masked, timestamp_masked, mapped_key))
        if self.accepted == self.max_section_len and not self.pressed:
            self.complete.set()
            return False


def prepare_input(events, mean, std, max_section_len=MAX_SECTION_LEN):
    ordered = sorted(events, key=lambda event: event[0])[:max_section_len]
    if len(ordered) < MIN_SECTION_KEYSTROKES:
        raise ValueError(
            f"Captured {len(ordered)} complete events; at least {MIN_SECTION_KEYSTROKES} are required."
        )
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


def capture_events(
    conn,
    listener_factory,
    max_section_len=MAX_SECTION_LEN,
    capture_timeout=30,
    unmasker: FIFOUnmasker | None = None,
):
    receive_exact(conn, b'START_TEST')
    capture = EventCapture(max_section_len=max_section_len, unmasker=unmasker)
    with listener_factory(on_press=capture.on_press, on_release=capture.on_release) as listener:
        listener.wait()
        conn.sendall(b'ACK')
        try:
            receive_exact(conn, b'END_TEST')
        except socket.timeout:
            raise TimeoutError("Timeout no END_TEST signal received.")

        capture.complete.wait(timeout=capture_timeout)
        if listener.running:
            listener.stop()
        listener.join()

    if capture.pressed:
        raise ValueError(f"Incomplete capture: {len(capture.pressed)} keys have no release event.")
    if len(capture.events) < MIN_SECTION_KEYSTROKES:
        raise ValueError(f"Section too short (captured {len(capture.events)}, min. {MIN_SECTION_KEYSTROKES}).")
    return capture


def capture_live_window(
    listener_factory,
    max_section_len=MAX_SECTION_LEN,
    capture_timeout=180,
    unmasker: FIFOUnmasker | None = None,
):
    """Przechwytywanie okna weryfikacyjnego z fizycznej klawiatury przez urządzenie HitM."""
    capture = EventCapture(max_section_len=max_section_len, unmasker=unmasker)
    print(f'LIVE_CAPTURE_READY (wpisz {max_section_len} znaków)...', flush=True)
    with listener_factory(on_press=capture.on_press, on_release=capture.on_release) as listener:
        listener.wait()
        finished = capture.complete.wait(timeout=capture_timeout)
        if listener.running:
            listener.stop()
        listener.join()
    if not finished and len(capture.events) < MIN_SECTION_KEYSTROKES:
        raise TimeoutError(
            f'Upłynął czas oczekiwania okna (zebrano {len(capture.events)}/{max_section_len} znaków).'
        )
    return capture


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Verify captured typing against the enrolled centroid (Etap 2 & Etap 3 HitM-PUF).'
    )
    # Tryb jednorazowego provisioning klucza urządzenia
    parser.add_argument('--provision-device', type=str, default=None,
                        help='Zarejestruj device_id w rejestrze serwera i zakończ.')
    parser.add_argument('--provision-key-hex', type=str, default=None,
                        help='64-znakowy hex klucza K_PUF zwrócony przez ESP32 w fazie ENROLL.')
    parser.add_argument('--device-registry', type=Path, default=DEFAULT_DEVICE_REGISTRY,
                        help='Ścieżka pliku JSON rejestru kluczy K_PUF.')

    # Parametry weryfikacji biometrycznej (Etap 2)
    parser.add_argument('--trace', type=Path, help='Opt-in sensitive event trace; file must not already exist.')
    parser.add_argument('--trial-id', help='Identifier matching the sender trial.')
    parser.add_argument('--user', type=int, default=0)
    parser.add_argument('--centroid', type=Path, default=CENTROID_PATH)
    parser.add_argument('--config', type=Path, help='Path to the attack manifest.')
    parser.add_argument('--model', type=Path, help='Path to trained encoder Keras model.')
    parser.add_argument('--result', type=Path, help='Write a private per-trial result.')
    parser.add_argument('--expected-keys-stdin', action='store_true',
                        help='Read expected dataset key IDs as JSON from standard input.')
    parser.add_argument('--salt', type=str, default=None,
                        help='Optional per-user secret salt matching the enrolled centroid.')

    # Parametry mechanizmu obronnego Etapu 3 (HitM-PUF)
    parser.add_argument('--hitm-enabled', action='store_true',
                        help='Włącz protokół uzgadniania sesji PUF i odmaskowanie FIFO.')
    parser.add_argument('--device-id', type=str, default='esp32-hitm-01',
                        help='Identyfikator zarejestrowanego urządzenia ESP32 HitM.')
    parser.add_argument('--control-port', type=int, default=DEFAULT_CONTROL_PORT,
                        help='Port TCP kanału sterującego (dla blind_relay_client.py).')
    parser.add_argument('--delta-max-ms', type=int, default=DEFAULT_DELTA_MAX_MS,
                        help='Maksymalna amplituda opóźnienia FIFO delta_max [ms].')
    parser.add_argument('--live-hitm', action='store_true',
                        help='Tryb weryfikacji ciągłej na żywo z fizycznej klawiatury (bez START_TEST).')
    parser.add_argument('--live-windows', type=int, default=1,
                        help='Liczba kolejnych okien weryfikacyjnych (z okresową resynchronizacją) w trybie --live-hitm.')

    args = parser.parse_args()
    if args.provision_device:
        if not args.provision_key_hex:
            parser.error('--provision-device wymaga podania --provision-key-hex.')
        return parser, args

    if not args.config or not args.model:
        parser.error('Weryfikacja wymaga podania --config oraz --model.')
    if (args.trace or args.result) and not args.trial_id:
        parser.error('--trace and --result require --trial-id')

    args.trace = resolve_trace_path(args.trace)
    if args.trace and args.trace.exists():
        raise FileExistsError(f'Trace already exists: {args.trace}')
    if args.result and args.result.exists():
        raise FileExistsError(f'Result already exists: {args.result}')
    return parser, args


def load_model_metadata(model, config_path, model_path):
    path_obj = Path(config_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"File not found: {path_obj}")
    with path_obj.open('r', encoding='utf-8') as f:
        config = json.load(f)
    if config['model_sha256'] != file_sha256(model_path):
        raise ValueError('Model does not match the attack manifest.')
    if config['model_metadata_sha256'] != file_sha256(model_metadata_path(model_path)):
        raise ValueError('Model metadata does not match the attack manifest.')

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
            f"Konflikt architektoniczny: Manifest podaje wymiar {config_embedding_dim}D, "
            f"a model Keras ({Path(model_path).name}) zwraca {embedding_dim}D."
        )
    if model_len is not None and config_model_len is not None and int(config_model_len) != model_len:
        raise ValueError(
            f"Konflikt architektoniczny: Manifest deklaruje okno {config_model_len}, "
            f"a model wymaga {model_len} zdarzeń."
        )

    if model_len is not None:
        max_section_len = int(model_len)
    elif config_model_len is not None:
        max_section_len = int(config_model_len)
    else:
        max_section_len = MAX_SECTION_LEN
    return embedding_dim, max_section_len


def load_verifier(centroid_path, config_path, model_path):
    meta = load_scaler_metadata(model_path)
    mean, std = scaler(meta)
    model = tf.keras.models.load_model(model_path)

    embedding_dim, max_section_len = load_model_metadata(model, config_path, model_path)
    if model_sequence_length(model, meta) != max_section_len:
        raise ValueError('Model input length does not match its configuration.')

    centroid = np.load(centroid_path)
    if (centroid.shape != (embedding_dim,) or not np.isfinite(centroid).all()
            or not np.isclose(np.linalg.norm(centroid), 1, atol=1e-4)):
        raise ValueError(
            f'Centroid must be a finite, normalized {embedding_dim}-dimensional vector (got shape {centroid.shape}).'
        )
    return model, mean, std, centroid, embedding_dim, max_section_len


def capture_typing_events(max_section_len=MAX_SECTION_LEN, unmasker: FIFOUnmasker | None = None):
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
            return capture_events(
                conn,
                keyboard.Listener,
                max_section_len=max_section_len,
                unmasker=unmasker,
            )


def score_typing_events(events, expected_keys, mean, std, model, centroid,
                        max_section_len=MAX_SECTION_LEN, salt=None):
    timing, keys = prepare_input(events, mean, std, max_section_len=max_section_len)
    count = int(np.count_nonzero(keys[0]))
    if expected_keys is not None and keys[0, :count].tolist() != expected_keys:
        raise ValueError(f'Captured key sequence differs from the expected sequence ({count} events).')
    embedding = model.predict({'timing': timing, 'keys': keys}, verbose=0)[0]
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The probe embedding cannot be L2-normalized.")
    protected = protect_embedding(embedding / norm, salt)
    similarity = np.dot(protected, centroid)
    if not np.isfinite(similarity):
        raise ValueError("Similarity is not finite; check the centroid and model.")
    return float(similarity), count


def write_private_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def _serialize_events(events):
    ordered = sorted(events, key=lambda event: event[0])
    origin = ordered[0][0]
    return [
        {
            'key': int(key),
            'press_ms': (press - origin) * 1000.0,
            'release_ms': (release - origin) * 1000.0,
        }
        for press, release, key in ordered
    ]


def write_trial_outputs(args, capture: EventCapture, similarity: float, count: int,
                        masked_similarity: float | None = None, unmask_stats: dict | None = None,
                        window_summaries: list[dict] | None = None):
    if args.trace:
        payload = {
            'trial_id': args.trial_id,
            'score': float(similarity),
            'target_user_id': args.user,
            'events': _serialize_events(capture.events),
        }
        if masked_similarity is not None:
            payload['masked_score'] = float(masked_similarity)
            payload['masked_events'] = _serialize_events(capture.masked_events)
        if unmask_stats is not None:
            payload['hitm_unmask_stats'] = unmask_stats
        if window_summaries is not None:
            payload['live_windows'] = window_summaries
        write_private_json(args.trace, payload)

    if args.result:
        payload = {
            'trial_id': args.trial_id,
            'target_user_id': args.user,
            'score': float(similarity),
            'event_count': count,
        }
        if masked_similarity is not None:
            payload['masked_score'] = float(masked_similarity)
        if unmask_stats is not None:
            payload['hitm_unmask_stats'] = unmask_stats
        if window_summaries is not None:
            payload['live_windows'] = window_summaries
        write_private_json(args.result, payload)


def main():
    parser, args = parse_arguments()

    # Faza 1: Rejestracja klucza urządzenia (provisioning)
    if args.provision_device:
        registry = DeviceRegistry(args.device_registry)
        registry.register_device(args.provision_device, args.provision_key_hex, user_id=args.user)
        print(f"Zarejestrowano urządzenie '{args.provision_device}' w {args.device_registry} (prawa 0600).")
        return

    model, mean, std, centroid, embedding_dim, max_section_len = load_verifier(
        args.centroid, config_path=args.config, model_path=args.model
    )

    expected_keys = None
    if args.expected_keys_stdin:
        expected_keys = json.load(sys.stdin)
        if (not isinstance(expected_keys, list) or not MIN_SECTION_KEYSTROKES <= len(expected_keys) <= max_section_len
                or any(type(key) is not int or not 1 <= key <= 255 for key in expected_keys)):
            parser.error(f'Expected keys must be a JSON list of {MIN_SECTION_KEYSTROKES} to {max_section_len} key IDs.')

    hitm_manager: HitMSessionManager | None = None
    unmasker: FIFOUnmasker | None = None

    try:
        if args.hitm_enabled:
            registry = DeviceRegistry(args.device_registry)
            k_puf = registry.get_device_key(args.device_id)
            hitm_manager = HitMSessionManager(
                device_id=args.device_id,
                k_puf=k_puf,
                delta_max_ms=args.delta_max_ms,
                control_port=args.control_port,
            )
            unmasker = hitm_manager.accept_and_handshake()
            print(
                f"HITM_HANDSHAKE_OK: device={args.device_id}, session={hitm_manager.session_id}, "
                f"delta_max_ms={args.delta_max_ms}",
                flush=True,
            )

        if args.live_hitm:
            from pynput import keyboard
            last_capture = None
            last_score = 0.0
            last_masked_score = None
            last_count = 0
            window_summaries = []
            for win_idx in range(1, args.live_windows + 1):
                if hitm_manager is not None:
                    # Okresowa resynchronizacja licznika na granicy każdego okna weryfikacyjnego
                    hitm_manager.resync_window(window_id=win_idx, event_index=0)
                    print(f"HITM_RESYNC_OK: window_id={win_idx}", flush=True)
                capture = capture_live_window(
                    keyboard.Listener,
                    max_section_len=max_section_len,
                    unmasker=unmasker,
                )
                score, count = score_typing_events(
                    capture.events, expected_keys, mean, std, model, centroid,
                    max_section_len=max_section_len, salt=args.salt,
                )
                masked_score = None
                if args.hitm_enabled:
                    masked_score, _ = score_typing_events(
                        capture.masked_events, expected_keys, mean, std, model, centroid,
                        max_section_len=max_section_len, salt=args.salt,
                    )
                stats_dict = unmasker.stats.summary() if unmasker else {}
                window_summaries.append({
                    'window_id': win_idx,
                    'unmasked_score': score,
                    'masked_score': masked_score,
                    'event_count': count,
                    'stats': stats_dict,
                })
                print(
                    f"[Window {win_idx}] UNMASKED_SCORE={score:.6f} | "
                    f"MASKED_SCORE={masked_score if masked_score is not None else 'N/A'} | "
                    f"STATS={stats_dict}",
                    flush=True,
                )
                last_capture, last_score, last_masked_score, last_count = capture, score, masked_score, count

            if last_capture is not None:
                write_trial_outputs(
                    args, last_capture, last_score, last_count,
                    masked_similarity=last_masked_score,
                    unmask_stats=unmasker.stats.summary() if unmasker else None,
                    window_summaries=window_summaries,
                )
                print("SIMILARITY_SCORE:", last_score)
        else:
            if hitm_manager is not None:
                hitm_manager.resync_window(window_id=1, event_index=0)
            capture = capture_typing_events(max_section_len=max_section_len, unmasker=unmasker)
            similarity, count = score_typing_events(
                capture.events, expected_keys, mean, std, model, centroid,
                max_section_len=max_section_len, salt=args.salt,
            )
            masked_similarity = None
            if args.hitm_enabled:
                masked_similarity, _ = score_typing_events(
                    capture.masked_events, expected_keys, mean, std, model, centroid,
                    max_section_len=max_section_len, salt=args.salt,
                )
            write_trial_outputs(
                args, capture, similarity, count,
                masked_similarity=masked_similarity,
                unmask_stats=unmasker.stats.summary() if unmasker else None,
            )
            print("SIMILARITY_SCORE:", similarity)
            if masked_similarity is not None:
                print("MASKED_SIMILARITY_SCORE:", masked_similarity)
    finally:
        if hitm_manager is not None:
            hitm_manager.close()


if __name__ == '__main__':
    main()