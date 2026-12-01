import struct
import random
import subprocess
import sys

from hardware.raspberry_pi.hil_injector.hid_keyboard import key_report
from shared_logic.hid.reports import (EMPTY_REPORT, KeyStateTracker, LINUX_KEYCODE_TO_HID_USAGE,
                                      MODIFIER_BITMASKS, pack_hid_keyboard_report)


def test_pack_preserves_boot_protocol_and_truncates_rollover():
    for modifier in (0, 2, 255):
        for keys in ([], [4], [4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3]):
            expected = keys[:6] + [0] * max(0, 6 - len(keys))
            assert pack_hid_keyboard_report(modifier, keys) == struct.pack('8B', modifier, 0, *expected)
    assert pack_hid_keyboard_report(0, []) == EMPTY_REPORT == bytes(8)


def test_character_reports_match_existing_layout():
    assert key_report('a') == bytes([0, 0, 4, 0, 0, 0, 0, 0])
    assert key_report('A') == bytes([2, 0, 4, 0, 0, 0, 0, 0])
    assert key_report('0') == bytes([0, 0, 39, 0, 0, 0, 0, 0])
    for offset, linux_code in enumerate((30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50,
                                         49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44)):
        character = chr(ord('a') + offset)
        assert LINUX_KEYCODE_TO_HID_USAGE[linux_code] == key_report(character)[2]
        assert key_report(character.upper())[2] == key_report(character)[2]
        assert key_report(character.upper())[0] == 2
    assert [MODIFIER_BITMASKS[code] for code in (29, 42, 56, 125, 97, 54, 100, 126)] == [1, 2, 4, 8, 16, 32, 64, 128]


def test_linux_key_state_and_rollover():
    state = KeyStateTracker()
    assert LINUX_KEYCODE_TO_HID_USAGE[30] == 4
    assert MODIFIER_BITMASKS[42] == 2
    assert state.apply(42, 1)
    assert state.apply(30, 1)
    assert state.report() == bytes([2, 0, 4, 0, 0, 0, 0, 0])
    assert not state.apply(30, 2)
    assert not state.apply(999, 1)
    assert state.apply(30, 0)
    assert state.apply(42, 0)
    assert state.report() == EMPTY_REPORT
    for code in (30, 48, 46, 32, 18, 33, 34):
        assert state.apply(code, 1)
    assert len(state.pressed_keys) == 7
    assert len(state.report()) == 8
    assert len([code for code in state.report()[2:] if code]) == 6


def test_pi_imports_do_not_load_host_only_dependencies():
    code = '''
import sys, types
import shared_logic
import shared_logic.hid.reports
import shared_logic.protocol.hitm_protocol
evdev = types.ModuleType('evdev')
evdev.InputDevice = object
evdev.ecodes = types.SimpleNamespace()
sys.modules['evdev'] = evdev
import hardware.raspberry_pi.hitm_relay.live_keyboard_relay
blocked = {'tensorflow', 'keras', 'matplotlib', 'seaborn', 'scipy', 'sklearn', 'pynput'}
loaded = blocked.intersection(name.split('.')[0] for name in sys.modules)
assert not loaded, loaded
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_tracker_matches_relay_state_over_random_transitions():
    rng = random.Random(42)
    state = KeyStateTracker()
    modifier_mask = 0
    held = set()
    codes = list(MODIFIER_BITMASKS) + list(LINUX_KEYCODE_TO_HID_USAGE) + [999]
    for _ in range(1000):
        code = rng.choice(codes)
        value = rng.choice((0, 1, 2))
        supported = value in (0, 1) and (code in MODIFIER_BITMASKS or code in LINUX_KEYCODE_TO_HID_USAGE)
        if supported and code in MODIFIER_BITMASKS:
            bit = MODIFIER_BITMASKS[code]
            modifier_mask = modifier_mask | bit if value else modifier_mask & ~bit
        elif supported:
            usage = LINUX_KEYCODE_TO_HID_USAGE[code]
            if value:
                held.add(usage)
            elif usage in held:
                held.remove(usage)
        assert state.apply(code, value) == supported
        keys = list(held)[:6]
        expected = struct.pack('8B', modifier_mask, 0, *(keys + [0] * (6 - len(keys))))
        assert state.report() == expected