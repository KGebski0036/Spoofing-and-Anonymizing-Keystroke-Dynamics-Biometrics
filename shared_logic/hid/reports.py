"""USB HID Boot Protocol keyboard reports without platform dependencies."""

import struct
from typing import Sequence

EMPTY_REPORT = bytes(8)

MODIFIER_BITMASKS = {
	29: 1, 42: 2, 56: 4, 125: 8,
	97: 16, 54: 32, 100: 64, 126: 128,
}

LINUX_KEYCODE_TO_HID_USAGE = {
	30: 4, 48: 5, 46: 6, 32: 7, 18: 8, 33: 9, 34: 10, 35: 11,
	23: 12, 36: 13, 37: 14, 38: 15, 50: 16, 49: 17, 24: 18,
	25: 19, 16: 20, 19: 21, 31: 22, 20: 23, 22: 24, 47: 25,
	17: 26, 45: 27, 21: 28, 44: 29,
	2: 30, 3: 31, 4: 32, 5: 33, 6: 34, 7: 35, 8: 36, 9: 37,
	10: 38, 11: 39,
	28: 40, 1: 41, 14: 42, 15: 43, 57: 44, 12: 45, 13: 46,
	26: 47, 27: 48, 43: 49, 39: 51, 40: 52, 41: 53, 51: 54,
	52: 55, 53: 56, 103: 82, 108: 81, 105: 80, 106: 79,
	58: 57, 111: 76, 102: 74, 107: 77, 104: 75, 109: 78,
}


def pack_hid_keyboard_report(modifier_mask: int, active_hid_codes: Sequence[int]) -> bytes:
	keys = list(active_hid_codes)[:6]
	keys.extend([0] * (6 - len(keys)))
	return struct.pack('8B', modifier_mask, 0, *keys)


def character_hid_usage(character: str) -> tuple[int, int]:
	if 'a' <= character <= 'z':
		return 0, ord(character) - ord('a') + 4
	if 'A' <= character <= 'Z':
		return 2, ord(character) - ord('A') + 4
	if '1' <= character <= '9':
		return 0, ord(character) - ord('1') + 30
	if character == '0':
		return 0, 39
	if character == ' ':
		return 0, 44
	raise ValueError(f'Unsupported character: {character!r}')


class KeyStateTracker:
	def __init__(self) -> None:
		self.modifier_mask = 0
		self.pressed_keys: set[int] = set()

	def apply(self, linux_keycode: int, value: int) -> bool:
		if value not in (0, 1):
			return False
		if linux_keycode in MODIFIER_BITMASKS:
			bit = MODIFIER_BITMASKS[linux_keycode]
			if value:
				self.modifier_mask |= bit
			else:
				self.modifier_mask &= ~bit
		elif linux_keycode in LINUX_KEYCODE_TO_HID_USAGE:
			usage = LINUX_KEYCODE_TO_HID_USAGE[linux_keycode]
			if value:
				self.pressed_keys.add(usage)
			else:
				self.pressed_keys.discard(usage)
		else:
			return False
		return True

	def report(self) -> bytes:
		return pack_hid_keyboard_report(self.modifier_mask, list(self.pressed_keys))