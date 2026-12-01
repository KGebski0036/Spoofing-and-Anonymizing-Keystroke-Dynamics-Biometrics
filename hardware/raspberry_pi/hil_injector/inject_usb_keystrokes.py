import argparse
import hashlib
import hmac
import json
import os
import secrets
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from config import *
from shared_logic.hid.reports import EMPTY_REPORT, pack_hid_keyboard_report
from shared_logic.protocol import schedule
from hardware.raspberry_pi.hil_injector import hid_keyboard as simulator


DEFAULT_ESP32_UART = '/dev/ttyUSB0'
DEFAULT_CDC_PATH = '/dev/ttyGS0'
DEFAULT_ESP32_BAUD = 115200
MAX_DELTA_MS_CAP = 120
UART_TIMEOUT_SEC = 3.0
MAX_FRAME_BYTES = 2048


def compute_mask_delay_sec(
    k_mask: bytes,
    window_id: int,
    event_index: int,
    delta_max_ms: int,
) -> float:
    delta_max_us = int(delta_max_ms) * 1000
    if delta_max_us <= 0:
        return 0.0
    payload = b'MASK-v1' + struct.pack('>II', window_id & 0xFFFFFFFF, event_index & 0xFFFFFFFF)
    digest = hmac.new(k_mask, payload, hashlib.sha256).digest()
    val = struct.unpack('>I', digest[:4])[0]
    delta_us = (val * (delta_max_us + 1)) >> 32
    return delta_us / 1_000_000.0


class FIFOMasker:
    """FIFO model with bounded delay amplitude, matching the relay implementation.

        t'_k = max(t_k, t'_{k-1}) + delta_{w, k},   delta_{w, k} in [0, delta_max]
    """

    def __init__(self, autonomous_delta_max_ms: int = 45):
        self._lock = threading.Lock()
        self._autonomous_delta_max_ms = int(autonomous_delta_max_ms)
        self._mode = 'AUTONOMOUS'
        self._session_id: Optional[str] = None
        self._k_mask: bytes = secrets.token_bytes(32)
        self._delta_max_ms: int = int(autonomous_delta_max_ms)
        self._window_id: int = 0
        self._event_index: int = 0
        self._last_scheduled: float = 0.0

    def activate_session(self, session_id: str, k_mask: bytes, delta_max_ms: int) -> None:
        with self._lock:
            self._mode = 'SYNCED'
            self._session_id = session_id
            self._k_mask = bytes(k_mask)
            self._delta_max_ms = int(delta_max_ms)
            self._window_id = 0
            self._event_index = 0
            self._last_scheduled = 0.0

    def resync_window(self, window_id: int, event_index: int = 0) -> None:
        with self._lock:
            self._window_id = int(window_id)
            self._event_index = int(event_index)
            self._last_scheduled = 0.0

    def revert_to_autonomous(self) -> None:
        with self._lock:
            self._mode = 'AUTONOMOUS'
            self._session_id = None
            self._k_mask = secrets.token_bytes(32)
            self._delta_max_ms = self._autonomous_delta_max_ms
            self._window_id = 0
            self._event_index = 0
            self._last_scheduled = 0.0

    def schedule_event(self, arrival_monotonic: float) -> tuple[float, float, int, int]:
        with self._lock:
            w = self._window_id
            k = self._event_index
            delta_s = compute_mask_delay_sec(self._k_mask, w, k, self._delta_max_ms)
            if self._last_scheduled > 0.0:
                t_prime = max(arrival_monotonic + delta_s, self._last_scheduled + 0.001)
            else:
                t_prime = arrival_monotonic + delta_s
            self._last_scheduled = t_prime
            self._event_index += 1
            return t_prime, delta_s, w, k

    def snapshot_state(self) -> dict:
        with self._lock:
            return {
                'mode': self._mode,
                'session_id': self._session_id,
                'delta_max_ms': self._delta_max_ms,
                'window_id': self._window_id,
                'event_index': self._event_index,
            }


class ESP32UARTClient:
    """ESP32 UART client (K_PUF never leaves the microcontroller)."""

    def __init__(self, port: str = DEFAULT_ESP32_UART, baud: int = DEFAULT_ESP32_BAUD):
        self.port = port
        self.baud = int(baud)
        self._lock = threading.Lock()
        self._ser = None

    def _ensure_open(self):
        import serial

        if self._ser is not None and self._ser.is_open:
            return self._ser
        self._ser = serial.Serial(
            port=self.port,
            baudrate=self.baud,
            timeout=UART_TIMEOUT_SEC,
            write_timeout=UART_TIMEOUT_SEC,
            dsrdtr=False,
            rtscts=False,
        )
        self._ser.dtr = False
        self._ser.rts = False
        time.sleep(0.1)
        self._ser.reset_input_buffer()
        return self._ser

    def request(self, payload: dict) -> dict:
        import serial

        wire = (json.dumps(payload, separators=(',', ':')) + '\n').encode('ascii')
        with self._lock:
            try:
                ser = self._ensure_open()
                ser.reset_input_buffer()
                ser.write(wire)
                ser.flush()

                deadline = time.monotonic() + UART_TIMEOUT_SEC
                while time.monotonic() < deadline:
                    raw = ser.readline(MAX_FRAME_BYTES)
                    if not raw:
                        continue
                    text = raw.decode('utf-8', errors='replace').strip()
                    if not text.startswith('{'):
                        continue
                    resp = json.loads(text)
                    if resp.get('type') == 'BOOT':
                        continue
                    return resp
                raise TimeoutError('Timed out waiting for an ESP32 response.')
            except (serial.SerialException, OSError) as exc:
                self.close()
                raise RuntimeError(f'ESP32 UART communication error: {exc}') from exc

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


class HitMControlBridge:
    """Bridge HitM control frames between CDC-ACM and ESP32 over UART without leaking keys."""

    def __init__(self, esp32_uart: str, cdc_path: str, esp32_baud: int = DEFAULT_ESP32_BAUD):
        self.cdc_path = cdc_path
        self.esp32 = ESP32UARTClient(esp32_uart, esp32_baud)
        self.masker = FIFOMasker()
        self.stop_event = threading.Event()
        self.cdc_ready = threading.Event()
        self.resync_ready = threading.Event()
        self.end_session_received = threading.Event()
        self.fatal_error: Optional[Exception] = None
        self._thread: Optional[threading.Thread] = None

    def _handle_control_message(self, req: dict) -> dict:
        msg_type = req.get('type')

        if msg_type == 'STATUS_REQ':
            esp_status = self.esp32.request({'type': 'STATUS'})
            return {
                'type': 'STATUS_RESP',
                'relay': self.masker.snapshot_state(),
                'esp32': esp_status,
            }

        if msg_type == 'HANDSHAKE_REQ':
            session_id = str(req.get('session_id', ''))
            nonce_hex = str(req.get('nonce', '')).lower()
            delta_max_ms = int(req.get('delta_max_ms', 45))
            if not session_id or len(nonce_hex) != 32:
                return {'type': 'ERROR', 'code': 'BAD_PARAMS', 'detail': 'Invalid session_id or nonce'}
            if not (0 <= delta_max_ms <= MAX_DELTA_MS_CAP):
                return {'type': 'ERROR', 'code': 'DELTA_RANGE', 'detail': f'Max allowed is {MAX_DELTA_MS_CAP} ms'}

            esp_resp = self.esp32.request({
                'type': 'DERIVE',
                'session_id': session_id,
                'nonce': nonce_hex,
                'delta_max_ms': delta_max_ms,
            })
            if esp_resp.get('type') != 'DERIVE_OK':
                return esp_resp

            # Keep k_mask in Raspberry Pi memory and remove it from the CDC response.
            k_mask_hex = esp_resp.pop('k_mask')
            k_mask = bytes.fromhex(k_mask_hex)
            self.masker.activate_session(session_id, k_mask, delta_max_ms)

            return {
                'type': 'HANDSHAKE_ACK',
                'device_id': esp_resp['device_id'],
                'session_id': esp_resp['session_id'],
                'nonce': esp_resp['nonce'],
                'delta_max_ms': esp_resp['delta_max_ms'],
                'hmac': esp_resp['hmac'],
            }

        if msg_type == 'RESYNC_REQ':
            session_id = str(req.get('session_id', ''))
            window_id = int(req.get('window_id', 0))
            event_index = int(req.get('event_index', 0))
            req_hmac = str(req.get('hmac', ''))

            esp_resp = self.esp32.request({
                'type': 'RESYNC',
                'session_id': session_id,
                'window_id': window_id,
                'event_index': event_index,
                'hmac': req_hmac,
            })
            if esp_resp.get('type') != 'RESYNC_OK':
                return esp_resp

            self.masker.resync_window(window_id=window_id, event_index=event_index)
            self.resync_ready.set()
            return {
                'type': 'RESYNC_ACK',
                'device_id': esp_resp['device_id'],
                'session_id': esp_resp['session_id'],
                'window_id': esp_resp['window_id'],
                'event_index': esp_resp['event_index'],
                'hmac': esp_resp['hmac'],
            }

        if msg_type == 'END_SESSION':
            self.masker.revert_to_autonomous()
            try:
                self.esp32.request({'type': 'END_SESSION'})
            except Exception:
                pass
            self.end_session_received.set()
            return {'type': 'END_SESSION_ACK'}

        return {'type': 'ERROR', 'code': 'UNKNOWN_TYPE', 'detail': str(msg_type)}

    def _cdc_loop(self) -> None:
        import serial

        try:
            self.esp32.request({'type': 'STATUS'})
            with serial.Serial(
                self.cdc_path,
                baudrate=115200,
                timeout=0.2,
                write_timeout=2.0,
            ) as cdc:
                time.sleep(0.05)
                cdc.reset_input_buffer()
                self.cdc_ready.set()
                while not self.stop_event.is_set():
                    raw = cdc.readline(MAX_FRAME_BYTES)
                    if not raw:
                        continue
                    text = raw.decode('utf-8', errors='replace').strip()
                    if '{' not in text:
                        continue
                    text = text[text.find('{'):]
                    req = None
                    try:
                        req = json.loads(text)
                        resp = self._handle_control_message(req)
                    except Exception as exc:
                        resp = {'type': 'ERROR', 'code': 'HITM_BRIDGE_EXCEPTION', 'detail': str(exc)}

                    # Enforce the trust boundary before forwarding the response.
                    resp.pop('k_mask', None)
                    resp.pop('k_puf', None)
                    out_bytes = (json.dumps(resp, separators=(',', ':')) + '\n').encode('utf-8')
                    cdc.write(out_bytes)
                    cdc.flush()
                    if isinstance(req, dict) and req.get('type') == 'END_SESSION':
                        break
        except Exception as exc:
            self.fatal_error = exc
            self.cdc_ready.set()
            self.resync_ready.set()

    def start(self, ready_timeout: float = 15.0) -> None:
        self._thread = threading.Thread(target=self._cdc_loop, name='hitm-cdc-bridge', daemon=True)
        self._thread.start()
        if not self.cdc_ready.wait(timeout=ready_timeout):
            raise TimeoutError(f'CDC-ACM channel {self.cdc_path} was not ready within {ready_timeout} s.')
        if self.fatal_error is not None:
            raise RuntimeError(f'Failed to initialize HitM bridge (UART/CDC): {self.fatal_error}') from self.fatal_error

    def wait_for_sync(self, timeout: float = 30.0) -> None:
        if not self.resync_ready.wait(timeout=timeout):
            raise TimeoutError(f'No RESYNC_REQ frame received on {self.cdc_path} within {timeout} s.')
        if self.fatal_error is not None:
            raise RuntimeError(f'HitM synchronization failed: {self.fatal_error}') from self.fatal_error

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.esp32.close()


def save_trace(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def transitions(events):
    boundaries = []
    for index, event in enumerate(schedule.validate_events(events)):
        boundaries.append((event['press_ms'], 1, index, event['key']))
        boundaries.append((event['release_ms'], 0, index, event['key']))
    return sorted(boundaries)


def _precision_sleep_until(target_monotonic: float, clock=time.monotonic, sleep=time.sleep) -> None:
    if clock is time.monotonic and sleep is time.sleep:
        while True:
            remaining = target_monotonic - clock()
            if remaining <= 0.0:
                return
            if remaining > 0.002:
                sleep(min(remaining - 0.0015, 0.05))
            else:
                while clock() < target_monotonic:
                    pass
                return
    else:
        remaining = target_monotonic - clock()
        if remaining > 0.0:
            sleep(remaining)


def connect_with_retry(host: str, port: int, timeout: float, retry_window: float = 20.0) -> socket.socket:
    deadline = time.monotonic() + retry_window
    last_exc: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            return socket.create_connection((host, port), timeout=timeout)
        except OSError as exc:
            last_exc = exc
            time.sleep(0.1)
    raise ConnectionError(f'Failed to connect to server {host}:{port}: {last_exc}') from last_exc


def send_schedule(device, events, clock=time.monotonic, sleep=time.sleep, masker: Optional[FIFOMasker] = None):
    held = set()
    writes = []
    start = clock()
    try:
        for offset, press, _, key in transitions(events):
            nominal_target = start + offset / 1000.0
            if masker is not None:
                target, delta_s, window_id, event_index = masker.schedule_event(nominal_target)
            else:
                target, delta_s, window_id, event_index = nominal_target, 0.0, None, None

            _precision_sleep_until(target, clock=clock, sleep=sleep)

            if press:
                held.add(key)
            else:
                held.remove(key)

            hid_keys = sorted(simulator.key_report(schedule.key_character(code))[2] for code in held)[:6]
            report = pack_hid_keyboard_report(0, hid_keys)

            before = clock()
            simulator.write_report(device, report)
            after = clock()

            entry = {
                'key': key,
                'action': 'press' if press else 'release',
                'planned_ms': offset,
                'before_ms': (before - start) * 1000.0,
                'after_ms': (after - start) * 1000.0,
            }
            if masker is not None:
                entry['masked_planned_ms'] = (target - start) * 1000.0
                entry['mask_delay_ms'] = delta_s * 1000.0
                entry['window_id'] = window_id
                entry['event_index'] = event_index
            writes.append(entry)
    finally:
        simulator.write_report(device, EMPTY_REPORT)

    return writes


def main():
    def interrupt_on_termination(signum, frame):
        raise SystemExit(f'Terminated by signal {signum}')

    signal.signal(signal.SIGTERM, interrupt_on_termination)
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, interrupt_on_termination)

    parser = argparse.ArgumentParser(description='Simulate empirical typing dynamics over USB HID (stages 2 and 3 HitM).')
    parser.add_argument('--profile', type=Path, help='Path to statistical profile.')
    parser.add_argument('--raw-schedule', type=Path, help='Path to raw JSON playback schedule.')
    parser.add_argument('--text', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trial-id', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--max-len', type=int, required=True, help='Maximum injected sequence length.')
    parser.add_argument('--trace', type=Path, help='Opt-in sensitive trace; must not already exist.')

    parser.add_argument('--hitm-enabled', action='store_true',
                        help='Enable PUF synchronization over UART/CDC-ACM and FIFO masking.')
    parser.add_argument('--esp32-uart', type=str, default=DEFAULT_ESP32_UART,
                        help='ESP32 PUF UART path (default: /dev/ttyUSB0).')
    parser.add_argument('--cdc-path', type=str, default=DEFAULT_CDC_PATH,
                        help='USB CDC-ACM virtual serial path (default: /dev/ttyGS0).')
    parser.add_argument('--esp32-baud', type=int, default=DEFAULT_ESP32_BAUD,
                        help='ESP32 UART baud rate (default: 115200).')
    parser.add_argument('--hitm-sync-timeout', type=float, default=30.0,
                        help='Timeout for server HANDSHAKE+RESYNC in seconds.')
    args = parser.parse_args()

    if args.trace and args.trace.exists():
        raise FileExistsError(f'Trace already exists: {args.trace}')

    if args.raw_schedule:
        events = json.loads(args.raw_schedule.read_text(encoding='utf-8'))
        events = events[:args.max_len]
        payload = {'trial_id': args.trial_id, 'mode': 'playback', 'events': events}
    elif args.profile:
        source = json.loads(args.profile.read_text(encoding='utf-8'))
        events = schedule.generate(args.text, source, args.seed, 'empirical')
        events = events[:args.max_len]
        payload = {'trial_id': args.trial_id, 'mode': 'empirical', 'seed': args.seed, 'events': events}
    else:
        parser.error("Specify either --profile or --raw-schedule.")

    bridge: Optional[HitMControlBridge] = None
    try:
        if args.hitm_enabled:
            bridge = HitMControlBridge(
                esp32_uart=args.esp32_uart,
                cdc_path=args.cdc_path,
                esp32_baud=args.esp32_baud,
            )
            bridge.start(ready_timeout=15.0)
            print('HITM_CDC_READY', flush=True)
            bridge.wait_for_sync(timeout=args.hitm_sync_timeout)
            payload['hitm_state'] = bridge.masker.snapshot_state()

        with HID_PATH.open('wb', buffering=0) as device:
            if args.hitm_enabled:
                conn_ctx = connect_with_retry(args.host, HOST_PORT, timeout=SOCKET_TIMEOUT)
            else:
                conn_ctx = socket.create_connection((args.host, HOST_PORT), timeout=SOCKET_TIMEOUT)
            with conn_ctx as connection:
                connection.sendall(b'START_TEST')
                simulator.wait_for_ack(connection)

                payload['writes'] = send_schedule(
                    device,
                    events,
                    masker=bridge.masker if bridge is not None else None,
                )

                connection.sendall(b'END_TEST')

        if bridge is not None:
            bridge.end_session_received.wait(timeout=3.0)
    finally:
        if bridge is not None:
            bridge.stop()

    if args.trace:
        save_trace(args.trace, payload)

    print(f"TRIAL {args.trial_id}: seed={args.seed} keys={len(events)} "
          f"writes={len(payload['writes'])}")


if __name__ == '__main__':
    main()