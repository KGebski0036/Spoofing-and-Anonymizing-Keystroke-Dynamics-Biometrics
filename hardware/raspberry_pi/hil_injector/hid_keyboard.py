from shared_logic.hid.reports import character_hid_usage, pack_hid_keyboard_report


def key_report(character):
    modifier, keycode = character_hid_usage(character)
    return pack_hid_keyboard_report(modifier, [keycode])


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
