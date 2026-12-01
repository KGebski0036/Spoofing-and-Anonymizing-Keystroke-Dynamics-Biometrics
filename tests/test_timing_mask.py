import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy_mask = ROOT / 'shared_logic' / 'timing_mask.py'
legacy_host = ROOT / '1_raspberry_pi_setup' / 'host_correlator.py'
legacy_available = legacy_mask.is_file() and legacy_host.is_file()
if legacy_available:
    mask = load('timing_mask', legacy_mask)
    relay = load('relay', ROOT / 'hardware' / 'raspberry_pi' / 'hitm_relay' / 'live_keyboard_relay.py')
    host = load('host_correlator', legacy_host)
    features = load('keystroke_features', ROOT / 'shared_logic' / 'biometrics' / 'features.py')

SERIAL = b'10000000a1b2c3d4'
SALT = b'test-salt'
USB_LATENCY_NS = 3_000_000
CLOCK_OFFSET_NS = 5_000_000_000_000


@unittest.skipUnless(legacy_available, 'Legacy timing_mask and host_correlator modules are absent from this workspace')
class TimingMaskTests(unittest.TestCase):
    def device(self, **kwargs):
        return mask.DeviceMask(SERIAL, SALT, session_id=b'\x11' * 32, **kwargs)

    def host(self, **kwargs):
        kwargs.setdefault('skew_ns', 10 ** 18)
        return mask.TimingCorrelator(SERIAL, SALT, **kwargs)

    def test_frames_do_not_carry_the_device_key(self):
        device = self.device()
        planned = device.plan(1_000_000, 4, mask.EDGE_PRESS)
        blob = device.hello_frame() + planned.frame + device.heartbeat_frame()
        self.assertNotIn(SERIAL, blob)
        self.assertNotIn(SALT, blob)
        self.assertNotIn(device.keys['delay'], blob)
        self.assertNotIn(device.keys['stream'], blob)
        self.assertNotIn(device.keys['mac'], blob)

    def test_scheduler_keeps_report_order_when_noise_would_invert(self):
        device = self.device(base_delay_us=1_000, jitter_max_us=0, min_gap_us=1_000)
        first = device.plan(0, 4, mask.EDGE_PRESS)
        second = device.plan(100_000, 4, mask.EDGE_RELEASE)
        self.assertGreaterEqual(second.due_ns, first.due_ns + 1_000_000)
        self.assertGreater(second.applied_delay_us, device.base_delay_us)

    def test_fast_typing_is_restored_from_sealed_time_not_host_arrival(self):
        device = self.device(base_delay_us=20_000, jitter_max_us=40_000, min_gap_us=1_000)
        correlator = self.host()
        physical = [
            (10_000_000, 4, mask.EDGE_PRESS),
            (18_000_000, 5, mask.EDGE_PRESS),
            (90_000_000, 4, mask.EDGE_RELEASE),
            (140_000_000, 5, mask.EDGE_RELEASE),
        ]
        wire = bytearray(device.hello_frame())
        planned = []
        reports = []
        state = relay.ReportState()
        for timestamp, usage, edge in physical:
            code = {4: relay.KEY_A, 5: relay.KEY_B}[usage]
            self.assertEqual(state.apply(code, edge), usage)
            item = device.plan(timestamp, usage, edge)
            planned.append(item)
            reports.append(state.report())
            wire.extend(item.frame)
            if item.sync_frame:
                wire.extend(item.sync_frame)

        self.assertLess(planned[1].due_ns - planned[0].due_ns, physical[1][0] - physical[0][0] + 80_000_000)
        correlator.feed_serial(bytes(wire), arrival_ns=1_000)
        for item in planned:
            host_ns = item.due_ns + USB_LATENCY_NS + CLOCK_OFFSET_NS
            correlator.feed_hid(host_ns, item.usage, item.edge)
        self.assertFalse(correlator.failed, correlator.reason)
        press_ms, release_ms, usages = correlator.section()
        self.assertEqual(usages, [4, 5])
        self.assertAlmostEqual(release_ms[0] - press_ms[0], 80.0, places=3)
        self.assertAlmostEqual(release_ms[1] - press_ms[1], 122.0, places=3)
        self.assertAlmostEqual(press_ms[1] - press_ms[0], 8.0, places=3)
        features.timing_features(press_ms, release_ms)

    def test_common_usb_offset_cancels_and_a_walk_fails_closed(self):
        device = self.device(jitter_max_us=0, base_delay_us=1_000, min_gap_us=0)
        correlator = self.host(residual_tolerance_ns=1_000_000)
        correlator.feed_serial(device.hello_frame(), 0)
        press = device.plan(1_000_000_000, 4, mask.EDGE_PRESS)
        release = device.plan(1_080_000_000, 4, mask.EDGE_RELEASE)
        correlator.feed_serial(press.frame + release.frame, 50)
        correlator.feed_hid(press.due_ns + CLOCK_OFFSET_NS + USB_LATENCY_NS, 4, mask.EDGE_PRESS)
        correlator.feed_hid(release.due_ns + CLOCK_OFFSET_NS + USB_LATENCY_NS, 4, mask.EDGE_RELEASE)
        self.assertFalse(correlator.failed, correlator.reason)
        restored = correlator.completed[0]
        host_hold = (restored.release_host_ns - restored.press_host_ns) / 1_000_000
        delay_hold = host_hold - (release.applied_delay_us - press.applied_delay_us) / 1_000
        self.assertAlmostEqual(delay_hold, restored.hold_ms, places=3)

        other = self.host(residual_tolerance_ns=1_000_000)
        other.feed_serial(device.hello_frame(), 0)
        extra = device.plan(1_200_000_000, 5, mask.EDGE_PRESS)
        other.feed_serial(press.frame + release.frame + extra.frame, 50)
        other.feed_hid(press.due_ns + CLOCK_OFFSET_NS, 4, mask.EDGE_PRESS)
        other.feed_hid(release.due_ns + CLOCK_OFFSET_NS + 50_000_000, 4, mask.EDGE_RELEASE)
        self.assertTrue(other.failed)
        self.assertIn('residual', other.reason)

    def test_counter_gap_usage_mismatch_and_hello_resync(self):
        device = self.device(jitter_max_us=0, base_delay_us=0, min_gap_us=0)
        correlator = self.host(expected_base_delay_us=0, expected_jitter_max_us=0)
        first = device.plan(10, 4, mask.EDGE_PRESS)
        second = device.plan(20, 4, mask.EDGE_RELEASE)
        correlator.feed_serial(device.hello_frame() + second.frame, 0)
        self.assertTrue(correlator.failed)

        restarted = self.device(jitter_max_us=0, base_delay_us=0, min_gap_us=0)
        correlator.feed_serial(restarted.hello_frame() + first.frame, 1_000)
        self.assertFalse(correlator.failed, correlator.reason)
        correlator.feed_hid(5_000, 5, mask.EDGE_PRESS)
        self.assertTrue(correlator.failed)
        self.assertIn('does not match', correlator.reason)

    def test_parser_ignores_a_forged_frame_and_keeps_the_next_valid_one(self):
        device = self.device()
        forged = bytearray(device.hello_frame())
        forged[-1] ^= 0xFF
        planned = device.plan(100, 4, mask.EDGE_PRESS)
        correlator = self.host()
        correlator.feed_serial(bytes(forged) + b'\x00\x01garbage' + planned.frame, 10)
        self.assertFalse(correlator.ready)
        correlator.feed_serial(device.hello_frame(), 20)
        self.assertTrue(correlator.ready)
        correlator.feed_serial(planned.frame, 30)
        correlator.feed_hid(planned.due_ns + CLOCK_OFFSET_NS, 4, mask.EDGE_PRESS)
        self.assertFalse(correlator.failed, correlator.reason)

    def test_relay_suppresses_the_seventh_key_and_snapshots_each_edge(self):
        device = self.device(jitter_max_us=0, base_delay_us=5_000, min_gap_us=1_000)
        written = []
        relay_box = relay.AnonymizingRelay(device, written.append, written.append, clock=lambda: 0)
        codes = [relay.KEY_A, relay.KEY_B, relay.KEY_C, relay.KEY_D, relay.KEY_E, relay.KEY_F, relay.KEY_G]
        for index, code in enumerate(codes):
            relay_box.handle(code, 1, t_phys_ns=index * 2_000_000)
        self.assertEqual(len(relay_box.planned), 6)
        self.assertEqual(relay_box.state.report()[2:8], bytes((4, 5, 6, 7, 8, 9)))
        self.assertIsNone(relay_box.handle(relay.KEY_G, 0, t_phys_ns=20_000_000))
        due = [item[0] for item in relay_box._queue]
        self.assertEqual(due, sorted(due))
        self.assertGreaterEqual(due[1] - due[0], 1_000_000)

    def test_gadget_script_exposes_keyboard_and_cdc_to_windows(self):
        script = (ROOT / 'hardware' / 'raspberry_pi' / 'usb_gadget' / 'setup_usb_gadget.sh').read_text(encoding='utf-8')
        self.assertIn('echo 0xEF > bDeviceClass', script)
        self.assertIn('echo 0x0105 > idProduct', script)
        self.assertIn('functions/acm.usb0', script)
        self.assertLess(script.index('hid.usb0'), script.index('functions/acm.usb0'))
        self.assertIn("configs/c.1/hid.usb0", script)
        self.assertIn("configs/c.1/acm.usb0", script)

    def test_host_filter_rejects_the_laptop_keyboard(self):
        self.assertTrue(host.gadget_identity(r'\\?\HID#VID_1D6B&PID_0105&MI_00#7'))
        self.assertFalse(host.gadget_identity(r'\\?\HID#VID_046D&PID_C31C&MI_00#8'))
        self.assertEqual(host.VK_TO_HID[0x41], 4)
        self.assertEqual(host.VK_TO_HID[0x31], 30)
        self.assertEqual(host.VK_TO_HID[0x30], 39)


class CurrentTimingMaskTests(unittest.TestCase):
    def test_fifo_order_and_deterministic_unmasking(self):
        from hardware.raspberry_pi.hil_injector.inject_usb_keystrokes import FIFOMasker
        from shared_logic.protocol.hitm_protocol import FIFOUnmasker

        key = bytes(range(32))
        masker = FIFOMasker()
        masker.activate_session('session', key, 60)
        unmasker = FIFOUnmasker(key, 60)
        previous = 0.0
        for timestamp in (1.0, 1.2, 1.4):
            scheduled, delay, window, index = masker.schedule_event(timestamp)
            self.assertGreater(scheduled, previous)
            self.assertEqual(window, 0)
            restored, actual_delay, actual_index = unmasker.unmask_event_timestamp(scheduled)
            self.assertEqual(index, actual_index)
            self.assertEqual(delay, actual_delay)
            self.assertAlmostEqual(restored, timestamp)
            previous = scheduled

    def test_fifo_retains_order_on_collision(self):
        from hardware.raspberry_pi.hil_injector.inject_usb_keystrokes import FIFOMasker

        masker = FIFOMasker(0)
        first = masker.schedule_event(1.0)[0]
        second = masker.schedule_event(1.0001)[0]
        self.assertAlmostEqual(second - first, 0.001)


if __name__ == '__main__':
    unittest.main()
