import argparse
import json
import sys
import time
from itertools import combinations
import serial

DEFAULT_PORT = '/dev/ttyUSB0'
DEFAULT_BAUD = 115200


def hex_to_bits(hex_str):
    return bin(int(hex_str, 16))[2:].zfill(len(hex_str) * 4)


def hamming_distance(b1, b2):
    return sum(c1 != c2 for c1, c2 in zip(b1, b2))


def wait_and_read_puf(port, baud):
    print("Oczekiwanie na podlaczenie ESP32 (zimny start)...")
    while True:
        try:
            with serial.Serial(port, baud, timeout=1) as ser:
                time.sleep(0.5)
                ser.reset_input_buffer()

                # Wyslanie zadania surowych danych PUF zgodnie z protokolem ESP32
                start = time.time()
                last_req = 0.0
                while time.time() - start < 8.0:
                    now = time.time()
                    if now - last_req >= 1.0:
                        ser.write(b'{"type":"RAW_PUF"}\n')
                        ser.flush()
                        last_req = now

                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    if not line:
                        continue

                    if line.startswith("PUF_DATA:"):
                        return line.split(":", 1)[1].strip()

                    if line.startswith("{"):
                        try:
                            msg = json.loads(line)
                            if msg.get("type") == "ERROR" and msg.get("code") == "FORBIDDEN":
                                raise RuntimeError(
                                    f"Odmowa dostepu z ESP32: {msg.get('detail')} "
                                    "(zwieraj PROVISION_PIN/GPIO4 do GND)"
                                )
                        except json.JSONDecodeError:
                            pass
        except serial.SerialException:
            time.sleep(0.2)


def evaluate_device(dev_idx, measurements):
    ref = measurements[0]
    n = len(ref)
    hd_intra_list = []

    print(f"\n--- WYNIKI DLA URZADZENIA {dev_idx} ---")
    for idx, m in enumerate(measurements[1:], start=2):
        hd = hamming_distance(ref, m)
        ber = (hd / n) * 100
        hd_intra_list.append(ber)
        print(f"Porownanie 1 vs {idx}: HD_intra = {hd}/{n} bitow (BER = {ber:.2f}%)")

    avg_uniformity = sum((m.count('1') / n) * 100 for m in measurements) / len(measurements)
    print(f"Srednia Jednorodnosc (Uniformity): {avg_uniformity:.2f}% (ideal: 50%)")

    if hd_intra_list:
        avg_ber = sum(hd_intra_list) / len(hd_intra_list)
        reliability = 100.0 - avg_ber
        print(f"Niezawodnosc (Reliability):        {reliability:.2f}% (ideal: 100%)")
    else:
        reliability = None
        print("Niezawodnosc (Reliability):        N/A (wymagane >= 2 proby)")

    return avg_uniformity, reliability


def main():
    parser = argparse.ArgumentParser(
        description="Testowanie Weak SRAM-PUF na ESP32 (Uniformity, Reliability, Uniqueness)."
    )
    parser.add_argument(
        "-t", "--trials",
        type=int,
        required=True,
        help="Liczba prob (zimnych startow) na kazde urzadzenie"
    )
    parser.add_argument(
        "-d", "--devices",
        type=int,
        required=True,
        help="Liczba urzadzen ESP32 do przetestowania"
    )
    parser.add_argument(
        "-p", "--port",
        default=DEFAULT_PORT,
        help=f"Port szeregowy (domyslnie: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "-b", "--baud",
        type=int,
        default=DEFAULT_BAUD,
        help=f"Predkosc transmisji UART (domyslnie: {DEFAULT_BAUD})"
    )
    args = parser.parse_args()

    if args.trials < 1 or args.devices < 1:
        print("Blad: --trials oraz --devices musza byc >= 1.", file=sys.stderr)
        sys.exit(1)

    all_devices_measurements = []

    for dev in range(1, args.devices + 1):
        print(f"\n================ URZADZENIE {dev}/{args.devices} ================")
        dev_measurements = []

        for trial in range(1, args.trials + 1):
            input(
                f"\n[Urzadzenie {dev}/{args.devices} | Pomiar {trial}/{args.trials}] "
                "ODLACZ kabel USB od ESP32 na 3-5 sekund (upewnij sie, ze GPIO4 jest zwarte do GND), "
                "nacisnij ENTER i podlacz urzadzenie ponownie..."
            )

            try:
                hex_data = wait_and_read_puf(args.port, args.baud)
            except RuntimeError as err:
                print(f"BLAD: {err}", file=sys.stderr)
                sys.exit(1)

            bits = hex_to_bits(hex_data)
            dev_measurements.append(bits)

            uniformity = (bits.count('1') / len(bits)) * 100
            print(f"Odebrano {len(bits)} bitow | Uniformity: {uniformity:.2f}%")
            print(f"Poczatek (HEX): {hex_data[:32]}...")

        all_devices_measurements.append(dev_measurements)
        evaluate_device(dev, dev_measurements)

    # Obliczenie Uniqueness (HD_inter) dla wielu urzadzen
    if args.devices > 1:
        print("\n================ PODSUMOWANIE MIEDZY URZADZENIAMI ================")
        refs = [m[0] for m in all_devices_measurements]
        n = len(refs[0])
        hd_inter_list = []

        for (i, r1), (j, r2) in combinations(enumerate(refs, start=1), 2):
            hd = hamming_distance(r1, r2)
            hd_pct = (hd / n) * 100
            hd_inter_list.append(hd_pct)
            print(f"Urzadzenie {i} vs Urzadzenie {j}: HD_inter = {hd}/{n} bitow ({hd_pct:.2f}%)")

        uniqueness = sum(hd_inter_list) / len(hd_inter_list)
        print(f"\nUnikalnosc (Uniqueness / srednie HD_inter): {uniqueness:.2f}% (ideal: 50%)")


if __name__ == "__main__":
    main()