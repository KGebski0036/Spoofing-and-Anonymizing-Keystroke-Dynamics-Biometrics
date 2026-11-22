"""
Wspólny moduł protokołu HitM-PUF i odmaskowania strumienia FIFO dla serwera weryfikacyjnego.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ==============================================================================
# STAŁE KONFIGURACYJNE PROTOKOLU
# ==============================================================================
DEFAULT_CONTROL_PORT = 65433
DEFAULT_DELTA_MAX_MS = 45
MAX_DELTA_MS_CAP = 120
CONTROL_TIMEOUT_SEC = 30.0
MAX_FRAME_BYTES = 2048


# ==============================================================================
# PRYMITYWY KRYPTOGRAFICZNE (RFC 5869 HKDF-SHA256 & HMAC-SHA256)
# ==============================================================================
def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    if not salt:
        salt = b'\x00' * 32
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int = 32) -> bytes:
    if not (0 < length <= 255 * 32):
        raise ValueError(f'Invalid HKDF output length: {length}')
    okm = bytearray()
    t = b''
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


@dataclass(frozen=True)
class SessionKeys:
    k_mask: bytes
    k_auth: bytes
    k_ctrl: bytes


def derive_session_keys(k_puf: bytes, nonce: bytes) -> SessionKeys:
    if len(k_puf) != 32:
        raise ValueError('K_PUF must be exactly 32 bytes (256 bits).')
    if len(nonce) != 16:
        raise ValueError('Server nonce must be exactly 16 bytes (128 bits).')
    prk = hkdf_extract(nonce, k_puf)
    return SessionKeys(
        k_mask=hkdf_expand(prk, b'hitm-mask-v1', 32),
        k_auth=hkdf_expand(prk, b'hitm-auth-v1', 32),
        k_ctrl=hkdf_expand(prk, b'hitm-ctrl-v1', 32),
    )


def compute_handshake_hmac(
    k_auth: bytes,
    device_id: str,
    session_id: str,
    nonce_hex: str,
    delta_max_ms: int,
) -> str:
    msg = f'HANDSHAKE-ACK-v1|{device_id}|{session_id}|{nonce_hex.lower()}|{int(delta_max_ms)}'.encode('ascii')
    return hmac.new(k_auth, msg, hashlib.sha256).hexdigest()


def compute_resync_req_hmac(
    k_ctrl: bytes,
    device_id: str,
    session_id: str,
    window_id: int,
    event_index: int,
) -> str:
    msg = f'RESYNC-REQ-v1|{device_id}|{session_id}|{int(window_id)}|{int(event_index)}'.encode('ascii')
    return hmac.new(k_ctrl, msg, hashlib.sha256).hexdigest()


def compute_resync_ack_hmac(
    k_ctrl: bytes,
    device_id: str,
    session_id: str,
    window_id: int,
    event_index: int,
) -> str:
    msg = f'RESYNC-ACK-v1|{device_id}|{session_id}|{int(window_id)}|{int(event_index)}'.encode('ascii')
    return hmac.new(k_ctrl, msg, hashlib.sha256).hexdigest()


def compute_mask_delay_us(
    k_mask: bytes,
    window_id: int,
    event_index: int,
    delta_max_ms: int,
) -> int:
    delta_max_us = int(delta_max_ms) * 1000
    if delta_max_us <= 0:
        return 0
    payload = b'MASK-v1' + struct.pack('>II', window_id & 0xFFFFFFFF, event_index & 0xFFFFFFFF)
    digest = hmac.new(k_mask, payload, hashlib.sha256).digest()
    val = struct.unpack('>I', digest[:4])[0]
    return (val * (delta_max_us + 1)) >> 32


def compute_mask_delay_sec(
    k_mask: bytes,
    window_id: int,
    event_index: int,
    delta_max_ms: int,
) -> float:
    return compute_mask_delay_us(k_mask, window_id, event_index, delta_max_ms) / 1_000_000.0


# ==============================================================================
# REJESTR KLUCZY URZĄDZEŃ PUF (FAZA PROVISIONING PO STRONIE SERWERA)
# ==============================================================================
class DeviceRegistry:
    """Przechowuje zarejestrowane w zaufanej fazie wdrożenia klucze K_PUF urządzeń."""

    def __init__(self, registry_path: Path):
        self.path = Path(registry_path)

    def _load_raw(self) -> dict:
        if not self.path.exists():
            return {'devices': {}}
        return json.loads(self.path.read_text(encoding='utf-8'))

    def _save_raw(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix('.tmp')
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, self.path)

    def register_device(self, device_id: str, k_puf_hex: str, user_id: Optional[int] = None) -> None:
        key_bytes = bytes.fromhex(k_puf_hex.strip())
        if len(key_bytes) != 32:
            raise ValueError('Klucz K_PUF musi mieć dokładnie 64 znaki hex (32 bajty).')
        data = self._load_raw()
        data['devices'][device_id] = {
            'k_puf_hex': key_bytes.hex(),
            'user_id': user_id,
            'provisioned_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        self._save_raw(data)

    def get_device_key(self, device_id: str) -> bytes:
        data = self._load_raw()
        entry = data.get('devices', {}).get(device_id)
        if not entry:
            raise KeyError(f'Urządzenie {device_id!r} nie jest zarejestrowane w {self.path}.')
        return bytes.fromhex(entry['k_puf_hex'])


# ==============================================================================
# ODMASKOWANIE STRUMIENIA ZDARZEŃ FIFO PO STRONIE SERWERA
# ==============================================================================
@dataclass
class UnmaskStats:
    window_id: int
    events_unmasked: int = 0
    clamped_inversions: int = 0
    deltas_ms: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        if not self.deltas_ms:
            return {
                'window_id': self.window_id,
                'events_unmasked': 0,
                'clamped_inversions': 0,
                'mean_mask_ms': 0.0,
                'p95_mask_ms': 0.0,
                'max_mask_ms': 0.0,
            }
        ordered = sorted(self.deltas_ms)
        p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
        return {
            'window_id': self.window_id,
            'events_unmasked': self.events_unmasked,
            'clamped_inversions': self.clamped_inversions,
            'mean_mask_ms': sum(ordered) / len(ordered),
            'p95_mask_ms': ordered[p95_idx],
            'max_mask_ms': ordered[-1],
        }


class FIFOUnmasker:
    """
    Odmaskowuje chronologiczny strumień surowych zdarzeń klawiszowych (press/release):
        t_k = t'_k - delta_{w, k}
    przed wyliczeniem cech HT, UD, DD i inferencją w sieci 1D-CNN.
    """

    def __init__(self, k_mask: bytes, delta_max_ms: int, window_id: int = 0, event_index: int = 0):
        self._lock = threading.Lock()
        self.k_mask = k_mask
        self.delta_max_ms = int(delta_max_ms)
        self.window_id = int(window_id)
        self.event_index = int(event_index)
        self.stats = UnmaskStats(window_id=self.window_id)

    def reset_window(self, window_id: int, event_index: int = 0) -> None:
        with self._lock:
            self.window_id = int(window_id)
            self.event_index = int(event_index)
            self.stats = UnmaskStats(window_id=self.window_id)

    def unmask_event_timestamp(self, masked_ts_sec: float) -> tuple[float, float, int]:
        with self._lock:
            k = self.event_index
            delta_s = compute_mask_delay_sec(self.k_mask, self.window_id, k, self.delta_max_ms)
            self.event_index += 1
            self.stats.events_unmasked += 1
            self.stats.deltas_ms.append(delta_s * 1000.0)
            return masked_ts_sec - delta_s, delta_s, k

    def record_clamped_inversion(self) -> None:
        with self._lock:
            self.stats.clamped_inversions += 1


# ==============================================================================
# MENEDŻER SESJI KANAŁU STERUJĄCEGO PO STRONIE SERWERA (TCP <-> BLIND RELAY)
# ==============================================================================
class HitMSessionManager:
    def __init__(
        self,
        device_id: str,
        k_puf: bytes,
        delta_max_ms: int = DEFAULT_DELTA_MAX_MS,
        control_port: int = DEFAULT_CONTROL_PORT,
        bind_host: str = '0.0.0.0',
    ):
        if not (0 <= delta_max_ms <= MAX_DELTA_MS_CAP):
            raise ValueError(f'delta_max_ms must be in [0, {MAX_DELTA_MS_CAP}].')
        self.device_id = device_id
        self.k_puf = k_puf
        self.delta_max_ms = int(delta_max_ms)
        self.control_port = int(control_port)
        self.bind_host = bind_host

        self.session_id: Optional[str] = None
        self.nonce_hex: Optional[str] = None
        self.keys: Optional[SessionKeys] = None
        self.unmasker: Optional[FIFOUnmasker] = None
        self._server_sock: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._conn_file = None

    def _exchange(self, payload: dict) -> dict:
        assert self._conn_file is not None
        wire = (json.dumps(payload, separators=(',', ':')) + '\n').encode('utf-8')
        self._conn_file.write(wire)
        raw = self._conn_file.readline(MAX_FRAME_BYTES)
        if not raw:
            raise ConnectionError('Ślepy przekaźnik zamknął połączenie kanału sterującego.')
        return json.loads(raw.decode('utf-8').strip())

    def accept_and_handshake(self, timeout_sec: float = CONTROL_TIMEOUT_SEC) -> FIFOUnmasker:
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.bind_host, self.control_port))
        self._server_sock.listen(1)
        self._server_sock.settimeout(timeout_sec)
        print(f'HITM_CONTROL_READY:{self.control_port}', flush=True)

        self._conn, _ = self._server_sock.accept()
        self._conn.settimeout(timeout_sec)
        self._conn_file = self._conn.makefile('rwb', buffering=0)

        nonce = secrets.token_bytes(16)
        self.nonce_hex = nonce.hex()
        self.session_id = f'sess-{secrets.token_hex(8)}'
        self.keys = derive_session_keys(self.k_puf, nonce)

        ack = self._exchange({
            'type': 'HANDSHAKE_REQ',
            'session_id': self.session_id,
            'nonce': self.nonce_hex,
            'delta_max_ms': self.delta_max_ms,
        })
        if ack.get('type') != 'HANDSHAKE_ACK':
            raise RuntimeError(f'Błąd uzgadniania sesji HitM: {ack}')
        if ack.get('device_id') != self.device_id:
            raise ValueError(
                f"Niezgodny device_id: oczekiwano {self.device_id!r}, odebrano {ack.get('device_id')!r}"
            )
        if ack.get('session_id') != self.session_id or ack.get('nonce') != self.nonce_hex:
            raise ValueError('Niezgodny session_id lub nonce w odpowiedzi HANDSHAKE_ACK.')
        if int(ack.get('delta_max_ms', -1)) != self.delta_max_ms:
            raise ValueError('Niezgodny parametr delta_max_ms w HANDSHAKE_ACK.')

        expected_hmac = compute_handshake_hmac(
            self.keys.k_auth, self.device_id, self.session_id, self.nonce_hex, self.delta_max_ms
        )
        received_hmac = str(ack.get('hmac', '')).lower()
        if not hmac.compare_digest(expected_hmac, received_hmac):
            raise PermissionError('Nieprawidłowy znacznik HMAC urządzenia HitM — odrzucono sesję!')

        self.unmasker = FIFOUnmasker(self.keys.k_mask, self.delta_max_ms, window_id=0, event_index=0)
        return self.unmasker

    def resync_window(self, window_id: int, event_index: int = 0) -> None:
        if not self.keys or not self.session_id or not self.unmasker:
            raise RuntimeError('Brak aktywnej sesji HitM do resynchronizacji.')
        req_mac = compute_resync_req_hmac(
            self.keys.k_ctrl, self.device_id, self.session_id, window_id, event_index
        )
        ack = self._exchange({
            'type': 'RESYNC_REQ',
            'session_id': self.session_id,
            'window_id': int(window_id),
            'event_index': int(event_index),
            'hmac': req_mac,
        })
        if ack.get('type') != 'RESYNC_ACK':
            raise RuntimeError(f'Błąd resynchronizacji okna {window_id}: {ack}')
        expected_ack = compute_resync_ack_hmac(
            self.keys.k_ctrl, self.device_id, self.session_id, window_id, event_index
        )
        if not hmac.compare_digest(expected_ack, str(ack.get('hmac', '')).lower()):
            raise PermissionError('Nieprawidłowy znacznik HMAC odpowiedzi RESYNC_ACK!')
        self.unmasker.reset_window(window_id=window_id, event_index=event_index)

    def close(self) -> None:
        if self._conn_file is not None:
            try:
                self._exchange({'type': 'END_SESSION', 'session_id': self.session_id})
            except Exception:
                pass
            try:
                self._conn_file.close()
            except Exception:
                pass
            self._conn_file = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None