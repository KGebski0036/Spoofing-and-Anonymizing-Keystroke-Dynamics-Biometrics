import argparse
import json
import statistics
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Optional

import serial
from serial.tools import list_ports

from config import PUF_CHARACTERIZATION_DIR

DEFAULT_BAUD = 115200
EXPECTED_RAW_BYTES = 330
EXPECTED_HEX_LEN = EXPECTED_RAW_BYTES * 2
HEX_CHARS = set("0123456789abcdefABCDEF")

# CP210x, CH340/CH9102, FTDI, and native Espressif USB interfaces.
ESP32_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}


def hex_to_bits(hex_str: str) -> str:
    return bin(int(hex_str, 16))[2:].zfill(len(hex_str) * 4)


def hamming_distance(b1: str, b2: str) -> int:
    if len(b1) != len(b2):
        raise ValueError(f"Bit string length mismatch: {len(b1)} vs {len(b2)}")
    return sum(c1 != c2 for c1, c2 in zip(b1, b2))


def is_valid_puf_hex(hex_str: str) -> bool:
    return len(hex_str) == EXPECTED_HEX_LEN and all(c in HEX_CHARS for c in hex_str)


def list_candidate_ports(port_arg: str) -> list[str]:
    ports = list(list_ports.comports())
    if port_arg != "auto":
        return [port_arg] if any(p.device == port_arg for p in ports) else []

    candidates = []
    for p in ports:
        dev = p.device
        if (p.vid in ESP32_USB_VIDS) or dev.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
            candidates.append(dev)
    return sorted(candidates)


def port_exists(port_name: str) -> bool:
    return any(p.device == port_name for p in list_ports.comports())


def wait_for_disconnect(port_name: str, cooldown_sec: float) -> None:
    if port_exists(port_name):
        print(f"DISCONNECT the ESP32 USB cable ({port_name})...")
        while port_exists(port_name):
            time.sleep(0.2)

    if cooldown_sec > 0:
        print(f"Disconnected. Waiting {cooldown_sec:.0f} s for SRAM discharge...", end="", flush=True)
        for remaining in range(int(cooldown_sec), 0, -1):
            print(f" {remaining}", end="", flush=True)
            time.sleep(1.0)
        frac = cooldown_sec - int(cooldown_sec)
        if frac > 0:
            time.sleep(frac)
        print(" -> OK.")


def probe_port_for_puf(port: str, baud: int, probe_timeout: float = 4.5) -> Optional[tuple[str, dict]]:
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.5
    ser.write_timeout = 1.0
    ser.dsrdtr = False
    ser.rtscts = False
    ser.dtr = False
    ser.rts = False

    try:
        ser.open()
    except (serial.SerialException, OSError):
        return None

    status_info = {}
    try:
        time.sleep(0.5)
        start = time.monotonic()
        last_req = 0.0
        puf_hex = None

        while time.monotonic() - start < probe_timeout:
            now = time.monotonic()
            if now - last_req >= 0.9:
                ser.write(b'{"type":"RAW_PUF"}\n')
                ser.flush()
                last_req = now

            raw_line = ser.readline(2048)
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            if line.startswith("PUF_DATA:"):
                candidate = line.split(":", 1)[1].strip()
                if is_valid_puf_hex(candidate):
                    puf_hex = candidate.lower()
                    break
                else:
                    print(
                        f"[{port}] Warning: incomplete PUF frame "
                        f"({len(candidate)}/{EXPECTED_HEX_LEN} HEX characters), retrying..."
                    )
                    continue

            if line.startswith("{"):
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if msg.get("type") == "BOOT":
                    status_info["device_id"] = msg.get("device_id")
                    status_info["puf_status"] = msg.get("puf_status")
                elif msg.get("type") == "ERROR" and msg.get("code") == "FORBIDDEN":
                    raise RuntimeError(
                        f"[{port}] ESP32 denied access: {msg.get('detail')} "
                        "(check the PROVISION_PIN / GPIO4 -> GND jumper)"
                    )

        if puf_hex is None:
            return None

        try:
            ser.reset_input_buffer()
            ser.write(b'{"type":"STATUS"}\n')
            ser.flush()
            st_deadline = time.monotonic() + 1.0
            while time.monotonic() < st_deadline:
                raw_line = ser.readline(1024)
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line.startswith("{"):
                    msg = json.loads(line)
                    if msg.get("type") == "STATUS_OK":
                        status_info = {
                            "device_id": msg.get("device_id"),
                            "enrolled": msg.get("enrolled"),
                            "puf_ready": msg.get("puf_ready"),
                            "puf_status": msg.get("puf_status"),
                        }
                        break
        except (serial.SerialException, OSError, json.JSONDecodeError):
            pass

        return puf_hex, status_info
    except (serial.SerialException, OSError):
        return None
    finally:
        try:
            ser.close()
        except Exception:
            pass


def wait_and_read_puf(port_arg: str, baud: int) -> tuple[str, str, dict]:
    print("CONNECT the ESP32 USB cable (waiting for its port)...")
    known_ports = set(list_candidate_ports(port_arg))

    while True:
        current_ports = list_candidate_ports(port_arg)
        if not current_ports:
            known_ports.clear()
            time.sleep(0.2)
            continue

        newly_appeared = [p for p in current_ports if p not in known_ports]
        ordered_ports = newly_appeared + [p for p in current_ports if p not in newly_appeared]
        known_ports = set(current_ports)

        for port in ordered_ports:
            result = probe_port_for_puf(port, baud)
            if result is not None:
                puf_hex, status_info = result
                return port, puf_hex, status_info

        time.sleep(0.3)


def evaluate_device(dev_idx: int, measurements: list[str], rfe_statuses: list[dict]) -> dict:
    ref = measurements[0]
    n = len(ref)
    hd_intra_list = []

    print(f"\n--- DEVICE {dev_idx} RESULTS ---")
    for idx, m in enumerate(measurements[1:], start=2):
        hd = hamming_distance(ref, m)
        ber = (hd / n) * 100.0
        hd_intra_list.append(ber)
        print(f"Comparison 1 vs {idx}: HD_intra = {hd}/{n} bits (BER = {ber:.2f}%)")

    uniformities = [(m.count("1") / n) * 100.0 for m in measurements]
    avg_uniformity = statistics.mean(uniformities)
    print(f"Average uniformity: {avg_uniformity:.2f}% (ideal: 50%)")

    summary = {
        "device_index": dev_idx,
        "trials": len(measurements),
        "bits": n,
        "uniformity_avg_pct": round(avg_uniformity, 4),
    }

    if hd_intra_list:
        avg_ber = statistics.mean(hd_intra_list)
        max_ber = max(hd_intra_list)
        min_ber = min(hd_intra_list)
        std_ber = statistics.stdev(hd_intra_list) if len(hd_intra_list) >= 2 else 0.0
        reliability = 100.0 - avg_ber
        print(
            f"BER (HD_intra):                    avg={avg_ber:.2f}%, "
            f"std={std_ber:.2f}%, min={min_ber:.2f}%, max={max_ber:.2f}%"
        )
        print(f"Reliability:                        {reliability:.2f}% (ideal: 100%)")
        summary.update({
            "ber_avg_pct": round(avg_ber, 4),
            "ber_std_pct": round(std_ber, 4),
            "ber_min_pct": round(min_ber, 4),
            "ber_max_pct": round(max_ber, 4),
            "reliability_pct": round(reliability, 4),
        })
    else:
        print("Reliability:                        N/A (at least 2 trials required)")

    enrolled_checks = [s for s in rfe_statuses if s.get("enrolled") is True]
    if enrolled_checks:
        ready_count = sum(1 for s in enrolled_checks if s.get("puf_ready") is True)
        print(f"Fuzzy Extractor (RFE READY):       {ready_count}/{len(enrolled_checks)}")
        summary["rfe_ready_count"] = ready_count
        summary["rfe_enrolled_trials"] = len(enrolled_checks)

    return summary


def save_results(output_path: Path, data: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark weak SRAM-PUF on ESP32 (uniformity, reliability, uniqueness)."
    )
    parser.add_argument("-t", "--trials", type=int, required=True, help="Number of cold starts per device")
    parser.add_argument("-d", "--devices", type=int, required=True, help="Number of ESP32 devices")
    parser.add_argument("-p", "--port", default="auto", help="Serial port or 'auto' (default: auto)")
    parser.add_argument("-b", "--baud", type=int, default=DEFAULT_BAUD, help=f"Baud rate (default: {DEFAULT_BAUD})")
    parser.add_argument(
        "-c", "--cooldown",
        type=float,
        default=5.0,
        help="Seconds after USB disconnect before SRAM remanence decays (default: 5.0)"
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=PUF_CHARACTERIZATION_DIR / "puf_benchmark_results.json",
        help="JSON file used for incremental result storage"
    )
    args = parser.parse_args()

    if args.trials < 1 or args.devices < 1:
        print("Error: --trials and --devices must be >= 1.", file=sys.stderr)
        sys.exit(1)

    results_store = {
        "config": {
            "trials_per_device": args.trials,
            "devices": args.devices,
            "cooldown_sec": args.cooldown,
            "expected_bits": EXPECTED_RAW_BYTES * 8,
        },
        "devices": [],
        "inter_device": {},
    }

    all_devices_bits: list[list[str]] = []
    last_port: Optional[str] = None

    for dev in range(1, args.devices + 1):
        print(f"\n================ DEVICE {dev}/{args.devices} ================")
        if last_port is not None:
            wait_for_disconnect(last_port, cooldown_sec=0)
            last_port = None

        input(
            f"Prepare DEVICE {dev} (USB cable disconnected, GPIO4 -> GND jumper) "
            "and press ENTER to begin the measurement series..."
        )

        dev_bits: list[str] = []
        dev_statuses: list[dict] = []
        dev_record = {"device_index": dev, "trials": []}
        results_store["devices"].append(dev_record)

        for trial in range(1, args.trials + 1):
            print(f"\n[Device {dev}/{args.devices} | Measurement {trial}/{args.trials}]")
            if last_port is not None:
                wait_for_disconnect(last_port, args.cooldown)
                last_port = None

            try:
                port_used, hex_data, status_info = wait_and_read_puf(args.port, args.baud)
            except RuntimeError as err:
                print(f"ERROR: {err}", file=sys.stderr)
                sys.exit(1)

            last_port = port_used
            bits = hex_to_bits(hex_data)
            dev_bits.append(bits)
            dev_statuses.append(status_info)

            uniformity = (bits.count("1") / len(bits)) * 100.0
            rfe_label = status_info.get("puf_status", "N/A")
            print(
                f"Port: {port_used} | Received {len(bits)} bits | "
                f"Uniformity: {uniformity:.2f}% | RFE: {rfe_label}"
            )
            print(f"Prefix (HEX): {hex_data[:32]}...")

            dev_record["trials"].append({
                "trial": trial,
                "port": port_used,
                "puf_hex": hex_data,
                "uniformity_pct": round(uniformity, 4),
                "status": status_info,
            })
            save_results(args.output, results_store)

        all_devices_bits.append(dev_bits)
        dev_record["summary"] = evaluate_device(dev, dev_bits, dev_statuses)
        save_results(args.output, results_store)

    if args.devices > 1:
        print("\n================ INTER-DEVICE SUMMARY ================")
        refs = [m[0] for m in all_devices_bits]
        n = len(refs[0])
        hd_inter_list = []
        pairs_summary = []

        for (i, r1), (j, r2) in combinations(enumerate(refs, start=1), 2):
            hd = hamming_distance(r1, r2)
            hd_pct = (hd / n) * 100.0
            hd_inter_list.append(hd_pct)
            pairs_summary.append({"pair": [i, j], "hd_bits": hd, "hd_pct": round(hd_pct, 4)})
            print(f"Device {i} vs Device {j}: HD_inter = {hd}/{n} bits ({hd_pct:.2f}%)")

        uniqueness = statistics.mean(hd_inter_list)
        print(f"\nUniqueness (average HD_inter): {uniqueness:.2f}% (ideal: 50%)")
        results_store["inter_device"] = {
            "pairs": pairs_summary,
            "uniqueness_avg_pct": round(uniqueness, 4),
        }
        save_results(args.output, results_store)

    print(f"\nSaved complete results to: {args.output}")


if __name__ == "__main__":
    main()