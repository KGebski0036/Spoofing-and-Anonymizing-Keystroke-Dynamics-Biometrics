#!/usr/bin/env python3
"""
Hardware-in-the-Middle (HitM) Keyboard Relay with PUF-Synchronized FIFO Masking.
Uruchamiany na Raspberry Pi 4B jako usługa systemd (pi-keyboard.service).
"""

import hashlib
import hmac
import json
import logging
import os
import queue
import secrets
import signal
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import serial
from evdev import InputDevice, ecodes

# ==============================================================================
# STAŁE KONFIGURACYJNE (można nadpisać zmiennymi środowiskowymi)
# ==============================================================================
DEV_PATH = os.environ.get(
    'HITM_KBD_DEV',
    '/dev/input/by-id/usb-CX_2.4G_Wireless_Receiver-event-kbd',
)
HID_PATH = os.environ.get('HITM_HID_PATH', '/dev/hidg0')
CDC_PATH = os.environ.get('HITM_CDC_PATH', '/dev/ttyGS0')
ESP32_UART_PATH = os.environ.get('HITM_ESP32_UART', '/dev/ttyUSB0')
ESP32_BAUD = int(os.environ.get('HITM_ESP32_BAUD', '115200'))

AUTONOMOUS_DELTA_MAX_MS = int(os.environ.get('HITM_DEFAULT_DELTA_MAX_MS', '45'))
MAX_DELTA_MS_CAP = int(os.environ.get('HITM_MAX_DELTA_MS_CAP', '120'))
UART_TIMEOUT_SEC = 3.0
MAX_FRAME_BYTES = 2048

EMPTY_REPORT = struct.pack('8B', 0, 0, 0, 0, 0, 0, 0, 0)

# ==============================================================================
# MAPOWANIE KLAWISZY EVDEV -> USB HID 6KRO (zgodne z bazowym relay.py)
# ==============================================================================
MODIFIERS = {
    ecodes.KEY_LEFTCTRL: 1,
    ecodes.KEY_LEFTSHIFT: 2,
    ecodes.KEY_LEFTALT: 4,
    ecodes.KEY_LEFTMETA: 8,
    ecodes.KEY_RIGHTCTRL: 16,
    ecodes.KEY_RIGHTSHIFT: 32,
    ecodes.KEY_RIGHTALT: 64,
    ecodes.KEY_RIGHTMETA: 128,
}

KEY_MAPPING = {
    ecodes.KEY_A: 4, ecodes.KEY_B: 5, ecodes.KEY_C: 6, ecodes.KEY_D: 7,
    ecodes.KEY_E: 8, ecodes.KEY_F: 9, ecodes.KEY_G: 10, ecodes.KEY_H: 11,
    ecodes.KEY_I: 12, ecodes.KEY_J: 13, ecodes.KEY_K: 14, ecodes.KEY_L: 15,
    ecodes.KEY_M: 16, ecodes.KEY_N: 17, ecodes.KEY_O: 18, ecodes.KEY_P: 19,
    ecodes.KEY_Q: 20, ecodes.KEY_R: 21, ecodes.KEY_S: 22, ecodes.KEY_T: 23,
    ecodes.KEY_U: 24, ecodes.KEY_V: 25, ecodes.KEY_W: 26, ecodes.KEY_X: 27,
    ecodes.KEY_Y: 28, ecodes.KEY_Z: 29,
    ecodes.KEY_1: 30, ecodes.KEY_2: 31, ecodes.KEY_3: 32, ecodes.KEY_4: 33,
    ecodes.KEY_5: 34, ecodes.KEY_6: 35, ecodes.KEY_7: 36, ecodes.KEY_8: 37,
    ecodes.KEY_9: 38, ecodes.KEY_0: 39,
    ecodes.KEY_ENTER: 40, ecodes.KEY_ESC: 41, ecodes.KEY_BACKSPACE: 42,
    ecodes.KEY_TAB: 43, ecodes.KEY_SPACE: 44, ecodes.KEY_MINUS: 45,
    ecodes.KEY_EQUAL: 46, ecodes.KEY_LEFTBRACE: 47, ecodes.KEY_RIGHTBRACE: 48,
    ecodes.KEY_BACKSLASH: 49, ecodes.KEY_SEMICOLON: 51, ecodes.KEY_APOSTROPHE: 52,
    ecodes.KEY_GRAVE: 53, ecodes.KEY_COMMA: 54, ecodes.KEY_DOT: 55, ecodes.KEY_SLASH: 56,
    ecodes.KEY_UP: 82, ecodes.KEY_DOWN: 81,
    ecodes.KEY_LEFT: 80, ecodes.KEY_RIGHT: 79,
    ecodes.KEY_CAPSLOCK: 57,
    ecodes.KEY_DELETE: 76, ecodes.KEY_HOME: 74, ecodes.KEY_END: 77,
    ecodes.KEY_PAGEUP: 75, ecodes.KEY_PAGEDOWN: 78,
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
logger = logging.getLogger('hitm_relay')


# ==============================================================================
# DETERMINISTYCZNY GENERATOR MASEK (identyczny z shared_logic/hitm_protocol.py)
# ==============================================================================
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


@dataclass
class ScheduledReport:
    target_monotonic: float
    report: bytes


class FIFOMasker:
    """
    Model kolejki FIFO z ograniczoną amplitudą opóźnień:
        t'_k = max(t_k, t'_{k-1}) + delta_k,   delta_k in [0, delta_max]
    Domyślnie pracuje w trybie AUTONOMOUS (losowy klucz ulotny) chroniącym przed
    keyloggerami w środowiskach niezaufanych; po uzgodnieniu sesji przełącza się
    na klucz sesyjny k_mask wyprowadzony przez ESP32.
    """

    def __init__(self, autonomous_delta_max_ms: int = AUTONOMOUS_DELTA_MAX_MS):
        self._lock = threading.Lock()
        self._autonomous_delta_max_ms = autonomous_delta_max_ms
        self._mode = 'AUTONOMOUS'
        self._session_id: Optional[str] = None
        self._k_mask: bytes = secrets.token_bytes(32)
        self._delta_max_ms: int = autonomous_delta_max_ms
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
            logger.info(
                'Aktywowano sesję zsynchronizowaną %s (delta_max=%d ms)',
                session_id,
                self._delta_max_ms,
            )

    def resync_window(self, window_id: int, event_index: int = 0) -> None:
        with self._lock:
            self._window_id = int(window_id)
            self._event_index = int(event_index)
            self._last_scheduled = 0.0
            logger.info(
                'Resynchronizacja okna: window_id=%d, event_index=%d',
                self._window_id,
                self._event_index,
            )

    def revert_to_autonomous(self) -> None:
        with self._lock:
            self._mode = 'AUTONOMOUS'
            self._session_id = None
            self._k_mask = secrets.token_bytes(32)
            self._delta_max_ms = self._autonomous_delta_max_ms
            self._window_id = 0
            self._event_index = 0
            self._last_scheduled = 0.0
            logger.info(
                'Powrót do trybu AUTONOMOUS (delta_max=%d ms)',
                self._delta_max_ms,
            )

    def schedule_event(self, arrival_monotonic: float) -> tuple[float, float, int, int]:
        with self._lock:
            w = self._window_id
            k = self._event_index
            delta_s = compute_mask_delay_sec(self._k_mask, w, k, self._delta_max_ms)
            base_t = max(arrival_monotonic, self._last_scheduled)
            t_prime = base_t + delta_s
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


# ==============================================================================
# KLIENT UART DO ESP32 (granica zaufania — K_PUF nigdy nie wraca do RPi)
# ==============================================================================
class ESP32UARTClient:
    def __init__(self, port: str = ESP32_UART_PATH, baud: int = ESP32_BAUD):
        self.port = port
        self.baud = baud
        self._lock = threading.Lock()
        self._ser: Optional[serial.Serial] = None

    def _ensure_open(self) -> serial.Serial:
        if self._ser is not None and self._ser.is_open:
            return self._ser
        # dsrdtr=False, rtscts=False zapobiega przypadkowemu resetowi ESP32 przy otwieraniu portu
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
        logger.info('Połączono z modułem ESP32 PUF na %s (%d bps)', self.port, self.baud)
        return self._ser

    def request(self, payload: dict) -> dict:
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
                        logger.warning('Odebrano asynchroniczną ramkę BOOT z ESP32: %s', resp)
                        continue
                    return resp
                raise TimeoutError('Przekroczono czas oczekiwania na odpowiedź ESP32.')
            except (serial.SerialException, OSError) as exc:
                self.close()
                raise RuntimeError(f'Błąd magistrali UART ESP32: {exc}') from exc

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


# ==============================================================================
# GŁÓWNY PRZEKAŹNIK HITM (evdev -> FIFO -> /dev/hidg0 + /dev/ttyGS0 <-> ESP32)
# ==============================================================================
class HitMRelay:
    def __init__(self):
        self.stop_event = threading.Event()
        self._cleaned_up = False
        self.dev: Optional[InputDevice] = None
        self.hid_fd: Optional[int] = None
        self.report_queue: queue.Queue[Optional[ScheduledReport]] = queue.Queue(maxsize=256)
        self.masker = FIFOMasker(AUTONOMOUS_DELTA_MAX_MS)
        self.esp32 = ESP32UARTClient(ESP32_UART_PATH, ESP32_BAUD)

    def open_devices(self) -> None:
        try:
            self.dev = InputDevice(DEV_PATH)
            self.dev.grab()
            logger.info('Przejęto klawiaturę na wyłączność (EVIOCGRAB): %s', self.dev.name)
        except FileNotFoundError:
            logger.error('Nie znaleziono urządzenia wejściowego: %s', DEV_PATH)
            sys.exit(1)
        except PermissionError:
            logger.error('Brak uprawnień do %s. Uruchom jako root / systemd.', DEV_PATH)
            sys.exit(1)

        try:
            self.hid_fd = os.open(HID_PATH, os.O_RDWR)
            logger.info('Otwarto wyjście USB HID Gadget: %s', HID_PATH)
        except OSError as exc:
            self.dev.ungrab()
            logger.error('Nie można otworzyć %s: %s', HID_PATH, exc)
            sys.exit(1)

    def write_hid_report(self, report: bytes) -> None:
        if self.hid_fd is None:
            return
        try:
            os.write(self.hid_fd, report)
        except OSError as exc:
            logger.warning('Błąd zapisu raportu HID (host uśpiony lub odłączony?): %s', exc)

    def _precision_sleep_until(self, target_monotonic: float) -> None:
        while not self.stop_event.is_set():
            remaining = target_monotonic - time.monotonic()
            if remaining <= 0.0:
                return
            if remaining > 0.002:
                time.sleep(min(remaining - 0.0015, 0.05))
            else:
                # Krótki spin-wait <1,5 ms dla zachowania precyzji submilisekundowej
                while time.monotonic() < target_monotonic and not self.stop_event.is_set():
                    pass
                return

    def hid_emitter_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self.report_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                self.report_queue.task_done()
                break
            try:
                self._precision_sleep_until(item.target_monotonic)
                if not self.stop_event.is_set():
                    self.write_hid_report(item.report)
            finally:
                self.report_queue.task_done()

    def _drain_fifo_queue(self, timeout_sec: float = 0.5) -> None:
        deadline = time.monotonic() + timeout_sec
        while not self.report_queue.empty() and time.monotonic() < deadline:
            time.sleep(0.005)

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
            delta_max_ms = int(req.get('delta_max_ms', AUTONOMOUS_DELTA_MAX_MS))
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

            # KRYTYCZNE: k_mask pozostaje wyłącznie w RAM Raspberry Pi
            # i zostaje bezwzględnie usunięte przed wysłaniem ramki na USB CDC-ACM
            k_mask_hex = esp_resp.pop('k_mask')
            k_mask = bytes.fromhex(k_mask_hex)
            self._drain_fifo_queue()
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

            self._drain_fifo_queue()
            self.masker.resync_window(window_id=window_id, event_index=event_index)
            return {
                'type': 'RESYNC_ACK',
                'device_id': esp_resp['device_id'],
                'session_id': esp_resp['session_id'],
                'window_id': esp_resp['window_id'],
                'event_index': esp_resp['event_index'],
                'hmac': esp_resp['hmac'],
            }

        if msg_type == 'END_SESSION':
            self._drain_fifo_queue()
            self.masker.revert_to_autonomous()
            try:
                self.esp32.request({'type': 'END_SESSION'})
            except Exception as exc:
                logger.warning('Ostrzeżenie podczas END_SESSION na ESP32: %s', exc)
            return {'type': 'END_SESSION_ACK'}

        return {'type': 'ERROR', 'code': 'UNKNOWN_TYPE', 'detail': str(msg_type)}

    def cdc_control_loop(self) -> None:
        while not self.stop_event.is_set():
            if not os.path.exists(CDC_PATH):
                time.sleep(0.5)
                continue
            try:
                with serial.Serial(CDC_PATH, baudrate=115200, timeout=0.5, write_timeout=2.0) as cdc:
                    logger.info('Nasłuch kanału sterującego USB CDC-ACM na %s', CDC_PATH)
                    while not self.stop_event.is_set():
                        raw = cdc.readline(MAX_FRAME_BYTES)
                        if not raw:
                            continue
                        try:
                            req = json.loads(raw.decode('utf-8').strip())
                            resp = self._handle_control_message(req)
                        except Exception as exc:
                            logger.exception('Błąd obsługi ramki sterującej CDC-ACM')
                            resp = {'type': 'ERROR', 'code': 'RELAY_EXCEPTION', 'detail': str(exc)}

                        # Dodatkowe zabezpieczenie granicy zaufania przed wyciekiem kluczy
                        resp.pop('k_mask', None)
                        resp.pop('k_puf', None)
                        out_bytes = (json.dumps(resp, separators=(',', ':')) + '\n').encode('utf-8')
                        cdc.write(out_bytes)
                        cdc.flush()
            except (serial.SerialException, OSError) as exc:
                logger.warning('Rozłączono kanał CDC-ACM %s (%s) — ponawianie za 1 s...', CDC_PATH, exc)
                time.sleep(1.0)

    def keyboard_input_loop(self) -> None:
        modifier_state = 0
        pressed_keys: set[int] = set()

        assert self.dev is not None
        for event in self.dev.read_loop():
            if self.stop_event.is_set():
                break
            if event.type != ecodes.EV_KEY:
                continue
            # Jawne odrzucanie autorepetycji (value == 2) dla wiarygodności biometrycznej
            if event.value not in (0, 1):
                continue

            if event.code in MODIFIERS:
                if event.value == 1:
                    modifier_state |= MODIFIERS[event.code]
                else:
                    modifier_state &= ~MODIFIERS[event.code]
            elif event.code in KEY_MAPPING:
                usb_code = KEY_MAPPING[event.code]
                if event.value == 1:
                    pressed_keys.add(usb_code)
                elif usb_code in pressed_keys:
                    pressed_keys.remove(usb_code)
            else:
                # Nieobsługiwane klawisze (np. multimedialne) nie przesuwają licznika masek
                continue

            arrival_t = time.monotonic()
            t_prime, _, _, _ = self.masker.schedule_event(arrival_t)

            keys = list(pressed_keys)[:6]
            keys += [0] * (6 - len(keys))
            report = struct.pack('8B', modifier_state, 0, *keys)
            self.report_queue.put(ScheduledReport(target_monotonic=t_prime, report=report))

    def _signal_handler(self, signum, frame) -> None:
        # Sygnał nie wykonuje operacji I/O ani logowania; uruchamia bezpieczne zwijanie stosu
        self.stop_event.set()
        raise SystemExit(0)

    def shutdown(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self.stop_event.set()
        logger.info('Zamykanie HitM Relay i zwalnianie zasobów...')
        try:
            self.report_queue.put_nowait(None)
        except queue.Full:
            pass
        self.write_hid_report(EMPTY_REPORT)
        if self.dev is not None:
            try:
                self.dev.ungrab()
            except Exception:
                pass
            try:
                self.dev.close()
            except Exception:
                pass
            self.dev = None
        if self.hid_fd is not None:
            try:
                os.close(self.hid_fd)
            except Exception:
                pass
            self.hid_fd = None
        self.esp32.close()

    def run(self) -> None:
        self.open_devices()
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        try:
            status = self.esp32.request({'type': 'STATUS'})
            logger.info('Status ESP32 PUF: %s', status)
        except Exception as exc:
            logger.warning('Brak odpowiedzi ESP32 przy starcie (%s) — aktywny tryb AUTONOMOUS.', exc)

        emitter_thread = threading.Thread(target=self.hid_emitter_loop, name='hid-emitter', daemon=True)
        cdc_thread = threading.Thread(target=self.cdc_control_loop, name='cdc-control', daemon=True)
        emitter_thread.start()
        cdc_thread.start()

        try:
            self.keyboard_input_loop()
        finally:
            self.shutdown()


if __name__ == '__main__':
    HitMRelay().run()