#!/usr/bin/env python3
"""Relay JSON frames between a TCP verification server and HitM CDC-ACM.

This Windows client has no access to K_PUF or session keys such as K_mask.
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


DEFAULT_SERVER_HOST = '127.0.0.1'
DEFAULT_CONTROL_PORT = 65433
HITM_USB_VID = 0x1D6B
HITM_USB_PID = 0x0104
SERIAL_BAUD = 115200
SERIAL_TIMEOUT_SEC = 2.5
MAX_SERIAL_RETRIES = 3
SOCKET_TIMEOUT_SEC = 30.0
MAX_FRAME_BYTES = 2048

FORBIDDEN_SECRET_FIELDS = {'k_puf', 'k_mask', 'k_auth', 'k_ctrl', 'secret'}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [BLIND-RELAY] [%(levelname)s] %(message)s',
)
logger = logging.getLogger('blind_relay')


class SecurityError(RuntimeError):
    """Raised when a trust-boundary violation is detected."""


def autodetect_hitm_com_port() -> str:
    candidates = [
        port.device
        for port in list_ports.comports()
        if port.vid == HITM_USB_VID and port.pid == HITM_USB_PID
    ]
    if len(candidates) == 1:
        logger.info('Automatically detected HitM CDC-ACM port: %s', candidates[0])
        return candidates[0]
    if len(candidates) > 1:
        raise RuntimeError(
            f'Multiple matching HitM ports detected ({candidates}); specify --com-port.'
        )
    available = [
        f'{p.device} (VID={p.vid}, PID={p.pid}, {p.description})'
        for p in list_ports.comports()
    ]
    raise RuntimeError(
        f'HitM device not found (VID=0x{HITM_USB_VID:04X}, PID=0x{HITM_USB_PID:04X}). '
        f'Available ports: {available}'
    )


def assert_no_secret_leak(frame: dict, direction: str) -> None:
    leaked = FORBIDDEN_SECRET_FIELDS.intersection(frame.keys())
    if leaked:
        raise SecurityError(
            f'TRUST-BOUNDARY VIOLATION ({direction}): secret fields detected: {sorted(leaked)}'
        )

def _read_json_frame(ser: serial.Serial) -> Optional[dict]:
    raw = ser.readline(MAX_FRAME_BYTES)
    if not raw:
        return None
    text = raw.decode('utf-8', errors='replace').strip()
    if '{' not in text:
        return None
    text = text[text.find('{'):]
    return json.loads(text)


def relay_session(com_port: str, server_host: str, control_port: int) -> None:
    with serial.Serial(
        port=com_port,
        baudrate=SERIAL_BAUD,
        timeout=SERIAL_TIMEOUT_SEC,
        write_timeout=SERIAL_TIMEOUT_SEC,
    ) as ser:
        time.sleep(0.05)
        ser.reset_input_buffer()
        logger.info('Opened USB CDC-ACM channel: %s', com_port)

        with socket.create_connection((server_host, control_port), timeout=SOCKET_TIMEOUT_SEC) as sock:
            sock.settimeout(SOCKET_TIMEOUT_SEC)
            logger.info('Connected to verification server %s:%d', server_host, control_port)

            sock_file = sock.makefile('rwb', buffering=0)
            while True:
                raw_from_server = sock_file.readline(MAX_FRAME_BYTES)
                if not raw_from_server:
                    logger.info('The server closed the control channel.')
                    break

                req = json.loads(raw_from_server.decode('utf-8').strip())
                assert_no_secret_leak(req, 'SERVER->HITM')
                wire_req = (json.dumps(req, separators=(',', ':')) + '\n').encode('utf-8')
                logger.info('Forwarding %s -> HitM', req.get('type'))

                resp = None
                for attempt in range(1, MAX_SERIAL_RETRIES + 1):
                    ser.write(wire_req)
                    ser.flush()
                    try:
                        resp = _read_json_frame(ser)
                    except json.JSONDecodeError as exc:
                        logger.warning('Malformed JSON frame from COM (attempt %d/%d): %s', attempt, MAX_SERIAL_RETRIES, exc)
                        resp = None
                    if resp is not None:
                        break
                    logger.warning(
                        'No response to %s (attempt %d/%d); retrying...',
                        req.get('type'),
                        attempt,
                        MAX_SERIAL_RETRIES,
                    )
                    ser.reset_input_buffer()

                if resp is None:
                    err = {'type': 'ERROR', 'code': 'HITM_TIMEOUT', 'detail': 'No response on COM port after retries'}
                    sock_file.write((json.dumps(err) + '\n').encode('utf-8'))
                    continue

                assert_no_secret_leak(resp, 'HITM->SERVER')
                logger.info('Forwarding %s -> server', resp.get('type'))

                sock_file.write((json.dumps(resp, separators=(',', ':')) + '\n').encode('utf-8'))

                if req.get('type') == 'END_SESSION':
                    break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Blind Windows relay for the HitM PUF device.')
    parser.add_argument('--server-host', default=DEFAULT_SERVER_HOST, help='Verification server IP address.')
    parser.add_argument('--control-port', type=int, default=DEFAULT_CONTROL_PORT, help='TCP control-channel port.')
    parser.add_argument('--com-port', default=None, help='HitM device COM port (for example, COM5); auto-detected by default.')
    parser.add_argument('--loop', action='store_true', help='Reconnect automatically for subsequent sessions.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    com_port: Optional[str] = args.com_port

    while True:
        try:
            active_port = com_port or autodetect_hitm_com_port()
            relay_session(active_port, args.server_host, args.control_port)
        except KeyboardInterrupt:
            logger.info('Stopped by user.')
            sys.exit(0)
        except Exception as exc:
            logger.error('Relay session failed: %s', exc)
            if not args.loop:
                sys.exit(1)
            time.sleep(2.0)

        if not args.loop:
            break
        time.sleep(0.5)


if __name__ == '__main__':
    main()