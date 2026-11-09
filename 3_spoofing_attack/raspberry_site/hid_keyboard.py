from pathlib import Path

def key_report(character):
    if 'a' <= character <= 'z':
        modifier, keycode = 0, ord(character) - ord('a') + 4
    elif 'A' <= character <= 'Z':
        modifier, keycode = 2, ord(character) - ord('A') + 4
    elif '1' <= character <= '9':
        modifier, keycode = 0, ord(character) - ord('1') + 30
    elif character == '0':
        modifier, keycode = 0, 39
    elif character == ' ':
        modifier, keycode = 0, 44
    else:
        raise ValueError(f'Unsupported character: {character!r}')
    return bytes((modifier, 0, keycode, 0, 0, 0, 0, 0))


def write_report(device, report):
    if device.write(report) != len(report):
        raise OSError('Incomplete HID report write')


def wait_for_ack(connection):
    response = b''
    while len(response) < 3:
        chunk = connection.recv(3 - len(response))
        if not chunk:
            raise ConnectionError('Connection closed before ACK')
        response += chunk
    if response != b'ACK':
        raise ValueError(f'Expected ACK, received {response!r}')
