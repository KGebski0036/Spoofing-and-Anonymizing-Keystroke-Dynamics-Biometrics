import struct
import sys
import signal
from evdev import InputDevice, categorize, ecodes

MODIFIERS = {
    ecodes.KEY_LEFTCTRL: 1,
    ecodes.KEY_LEFTSHIFT: 2,
    ecodes.KEY_LEFTALT: 4,
    ecodes.KEY_LEFTMETA: 8,
    ecodes.KEY_RIGHTCTRL: 16,
    ecodes.KEY_RIGHTSHIFT: 32,
    ecodes.KEY_RIGHTALT: 64,
    ecodes.KEY_RIGHTMETA: 128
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
    ecodes.KEY_PAGEUP: 75, ecodes.KEY_PAGEDOWN: 78
}

DEV_PATH = '/dev/input/by-id/usb-CX_2.4G_Wireless_Receiver-event-kbd'
HID_PATH = '/dev/hidg0'


def write_report(modifier_state, keys):
    report = struct.pack('8B', modifier_state, 0, *keys)
    with open(HID_PATH, 'rb+') as f:
        f.write(report)

def clean_exit(signum, frame):
    dev.ungrab()
    write_report(0, [0] * 6)
    sys.exit(0)

def getInputDevice():
    try:
        dev = InputDevice(DEV_PATH)
        dev.grab()
        print(f"Connected device: {dev.name}")
        return dev
    except FileNotFoundError:
        print(f"Error device path {DEV_PATH} did not found")
        sys.exit(1)
    except PermissionError:
        print("Permission Error. Try to run as sudo")
        sys.exit(1)

def isPressOrReleaseEvent(event):
    return event.value in [0, 1]

def handleModifiersState(event, modifier_state):
    if event.value == 1:
        modifier_state |= MODIFIERS[event.code]
    elif event.value == 0:
       modifier_state &= ~MODIFIERS[event.code]
    return modifier_state

def handlePressedKeys(event, pressed_keys):
    usb_code = KEY_MAPPING[event.code]
    if event.value == 1:
        pressed_keys.add(usb_code)
    elif event.value == 0 and usb_code in pressed_keys:
        pressed_keys.remove(usb_code)

def getPressedKeysList(pressed_keys):
    keys = list(pressed_keys)[:6]
    keys += [0] * (6 - len(keys))
    return keys

def main():
    modifier_state = 0
    pressed_keys = set()

    for event in dev.read_loop():
        if event.type == ecodes.EV_KEY:
            if not isPressOrReleaseEvent(event):
                continue

            if event.code in MODIFIERS:
                modifier_state = handleModifiersState(event, modifier_state)
            
            elif event.code in KEY_MAPPING:
                handlePressedKeys(event, pressed_keys)

            keys = getPressedKeysList(pressed_keys)

            write_report(modifier_state, keys)


if __name__ == '__main__':
    dev = getInputDevice()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, clean_exit)
    main()