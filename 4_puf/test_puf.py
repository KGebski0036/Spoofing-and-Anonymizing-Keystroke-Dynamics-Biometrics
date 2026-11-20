import serial
import time

PORT = '/dev/ttyUSB0'
BAUD = 115200
NUM_MEASUREMENTS = 5

def hex_to_bits(hex_str):
    return bin(int(hex_str, 16))[2:].zfill(len(hex_str) * 4)

def hamming_distance(b1, b2):
    return sum(c1 != c2 for c1, c2 in zip(b1, b2))

def wait_and_read_puf():
    print("\nOczekiwanie na podlaczenie ESP32S (zimny start)...")
    while True:
        try:
            with serial.Serial(PORT, BAUD, timeout=3) as ser:
                start = time.time()
                while time.time() - start < 5:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    if line.startswith("PUF_DATA:"):
                        return line.split(":")[1]
        except serial.SerialException:
            time.sleep(0.2)

measurements = []

for i in range(NUM_MEASUREMENTS):
    input(f"\n[Pomiar {i+1}/{NUM_MEASUREMENTS}] ODLACZ kabel USB od ESP32 na 3-5 sekund, nacisnij ENTER i podlacz go ponownie...")

    hex_data = wait_and_read_puf()
    bits = hex_to_bits(hex_data)
    measurements.append(bits)

    uniformity = (bits.count('1') / len(bits)) * 100
    print(f"Odebrano {len(bits)} bitow | Uniformity: {uniformity:.2f}%")
    print(f"Poczatek (HEX): {hex_data[:32]}...")

ref = measurements[0]
n = len(ref)
hd_intra_list = []

print("\n--- WYNIKI TESTU PUF ---")
for idx, m in enumerate(measurements[1:], start=2):
    hd = hamming_distance(ref, m)
    ber = (hd / n) * 100
    hd_intra_list.append(ber)
    print(f"Porownanie 1 vs {idx}: HD_intra = {hd}/{n} bitow (BER = {ber:.2f}%)")

avg_ber = sum(hd_intra_list) / len(hd_intra_list)
reliability = 100.0 - avg_ber
avg_uniformity = sum((m.count('1') / n) * 100 for m in measurements) / len(measurements)

print(f"\nSrednia Jednorodnosc (Uniformity): {avg_uniformity:.2f}% (ideal: 50%)")
print(f"Niezawodnosc (Reliability):        {reliability:.2f}% (ideal: 100%)")