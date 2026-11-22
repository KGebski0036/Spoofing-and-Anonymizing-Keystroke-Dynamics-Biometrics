#!/usr/bin/env python3
"""
Blind Relay Client (Host Windows 11).
Pośredniczy wyłącznie w przekazywaniu ramek JSON między serwerem weryfikacyjnym (TCP)
a wirtualnym portem szeregowym CDC-ACM urządzenia HitM (USB Composite).
Nie posiada dostępu do klucza głównego K_PUF ani klucza sesyjnego K_mask.
"""

import argparse
import json
import logging
import socket
import sys
import time
from typing import Optional

import serial
from serial.tools import list_ports

# ==============================================================================
# STAŁE KONFIGURACYJNE
# ==============================================================================
DEFAULT_SERVER_HOST = '127.0.0.1'
DEFAULT_CONTROL_PORT = 65433
HITM_USB_VID = 0x1D6B
HITM_USB_PID = 0x0104
SERIAL_BAUD = 115200
SERIAL_TIMEOUT_SEC = 5.0
SOCKET_TIMEOUT_SEC = 30.0
MAX_FRAME_BYTES = 2048

FORBIDDEN_SECRET_FIELDS = {'k_puf', 'k_mask', 'k_auth', 'k_ctrl', 'secret'}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [BLIND-RELAY] [%(levelname)s] %(message)s',
)
logger = logging.getLogger('blind_relay')


class SecurityError(RuntimeError):
    """Wyjątek zgłaszany przy wykryciu naruszenia granicy zaufania."""


def autodetect_hitm_com_port() -> str:
    candidates = [
        port.device
        for port in list_ports.comports()
        if port.vid == HITM_USB_VID and port.pid == HITM_USB_PID
    ]
    if len(candidates) == 1:
        logger.info('Automatycznie wykryto port HitM CDC-ACM: %s', candidates[0])
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f'Wykryto wiele pasujących portów HitM ({candidates}); podaj jawnie --com-port.'
        )
    available = [
        f'{p.device} (VID={p.vid}, PID={p.pid}, {p.description})'
        for p in list_ports.comports()
    ]
    raise RuntimeError(
        f'Nie znaleziono urządzenia HitM (VID=0x{HITM_USB_VID:04X}, PID=0x{HITM_USB_PID:04X}). '
        f'Dostępne porty: {available}'
    )


def assert_no_secret_leak(frame: dict, direction: str) -> None:
    leaked = FORBIDDEN_SECRET_FIELDS.intersection(frame.keys())
    if leaked:
        raise SecurityError(
            f'NARUSZENIE GRANICY ZAUFANIA ({direction}): wykryto tajne pola {sorted(leaked)}!'
        )


def relay_session(com_port: str, server_host: str, control_port: int) -> None:
    with serial.Serial(
        port=com_port,
        baudrate=SERIAL_BAUD,
        timeout=SERIAL_TIMEOUT_SEC,
        write_timeout=SERIAL_TIMEOUT_SEC,
    ) as ser:
        ser.reset_input_buffer()
        logger.info('Otwarto kanał USB CDC-ACM: %s', com_port)

        with socket.create_connection((server_host, control_port), timeout=SOCKET_TIMEOUT_SEC) as sock:
            sock.settimeout(SOCKET_TIMEOUT_SEC)
            logger.info('Połączono z serwerem weryfikacyjnym %s:%d', server_host, control_port)

            sock_file = sock.makefile('rwb', buffering=0)
            while True:
                raw_from_server = sock_file.readline(MAX_FRAME_BYTES)
                if not raw_from_server:
                    logger.info('Serwer zamknął kanał sterujący.')
                    break

                req = json.loads(raw_from_server.decode('utf-8').strip())
                assert_no_secret_leak(req, 'SERVER->HITM')
                logger.info('Przekazywanie %s -> HitM', req.get('type'))

                ser.write((json.dumps(req, separators=(',', ':')) + '\n').encode('utf-8'))
                ser.flush()

                raw_from_hitm = ser.readline(MAX_FRAME_BYTES)
                if not raw_from_hitm:
                    err = {'type': 'ERROR', 'code': 'HITM_TIMEOUT', 'detail': 'No response on COM port'}
                    sock_file.write((json.dumps(err) + '\n').encode('utf-8'))
                    continue

                resp = json.loads(raw_from_hitm.decode('utf-8').strip())
                assert_no_secret_leak(resp, 'HITM->SERVER')
                logger.info('Przekazywanie %s -> Serwer', resp.get('type'))

                sock_file.write((json.dumps(resp, separators=(',', ':')) + '\n').encode('utf-8'))

                if req.get('type') == 'END_SESSION':
                    break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Ślepy przekaźnik Windows dla urządzenia HitM PUF.')
    parser.add_argument('--server-host', default=DEFAULT_SERVER_HOST, help='Adres IP serwera weryfikacyjnego.')
    parser.add_argument('--control-port', type=int, default=DEFAULT_CONTROL_PORT, help='Port TCP kanału sterującego.')
    parser.add_argument('--com-port', default=None, help='Port COM urządzenia HitM (np. COM5); domyślnie autodetekcja.')
    parser.add_argument('--loop', action='store_true', help='Automatycznie wznawiaj połączenie dla kolejnych sesji.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    com_port: Optional[str] = args.com_port

    while True:
        try:
            active_port = com_port or autodetect_hitm_com_port()
            relay_session(active_port, args.server_host, args.control_port)
        except KeyboardInterrupt:
            logger.info('Zatrzymano przez użytkownika.')
            sys.exit(0)
        except Exception as exc:
            logger.error('Błąd sesji przekaźnika: %s', exc)
            if not args.loop:
                sys.exit(1)
            time.sleep(2.0)

        if not args.loop:
            break
        time.sleep(0.5)


if __name__ == '__main__':
    main()