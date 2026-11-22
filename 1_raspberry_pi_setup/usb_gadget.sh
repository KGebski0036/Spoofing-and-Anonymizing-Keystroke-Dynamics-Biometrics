#!/bin/bash
set -euo pipefail

GADGET_DIR="/sys/kernel/config/usb_gadget/rpi-keyboard"
ID_VENDOR="0x1d6b"     # Linux Foundation
ID_PRODUCT="0x0104"    # Multifunction Composite Gadget
SERIAL_NUM="cbe1nsnnd"
MANUFACTURER="Raspberry Pi"
PRODUCT="Pi USB Keyboard HitM"

modprobe libcomposite

# Bezpieczne odmontowanie istniejącej konfiguracji przy ponownym uruchomieniu
if [ -d "${GADGET_DIR}" ]; then
    if [ -f "${GADGET_DIR}/UDC" ] && [ -n "$(cat "${GADGET_DIR}/UDC")" ]; then
        echo "" > "${GADGET_DIR}/UDC" || true
        sleep 0.5
    fi
    rm -f "${GADGET_DIR}/configs/c.1/hid.usb0"
    rm -f "${GADGET_DIR}/configs/c.1/acm.usb0"
    rmdir "${GADGET_DIR}/configs/c.1/strings/0x409" 2>/dev/null || true
    rmdir "${GADGET_DIR}/configs/c.1" 2>/dev/null || true
    rmdir "${GADGET_DIR}/functions/hid.usb0" 2>/dev/null || true
    rmdir "${GADGET_DIR}/functions/acm.usb0" 2>/dev/null || true
    rmdir "${GADGET_DIR}/strings/0x409" 2>/dev/null || true
    rmdir "${GADGET_DIR}" 2>/dev/null || true
fi

mkdir -p "${GADGET_DIR}"
cd "${GADGET_DIR}"

echo "${ID_VENDOR}"  > idVendor
echo "${ID_PRODUCT}" > idProduct
echo 0x0200          > bcdDevice    # v2.0.0 (Etap 3 Composite HitM)
echo 0x0200          > bcdUSB       # USB 2.0

# Klasa Miscellaneous + Interface Association Descriptor (IAD) — wymagane przez Windows 10/11
# do równoczesnego załadowania sterowników hidusb.sys oraz usbser.sys
echo 0xEF            > bDeviceClass
echo 0x02            > bDeviceSubClass
echo 0x01            > bDeviceProtocol

mkdir -p strings/0x409
echo "${SERIAL_NUM}"   > strings/0x409/serialnumber
echo "${MANUFACTURER}" > strings/0x409/manufacturer
echo "${PRODUCT}"      > strings/0x409/product

mkdir -p configs/c.1/strings/0x409
echo "HitM Composite Keyboard + CDC-ACM" > configs/c.1/strings/0x409/configuration
echo 500 > configs/c.1/MaxPower

# ------------------------------------------------------------------------------
# Funkcja 1: Klawiatura USB HID Boot Protocol (/dev/hidg0)
# ------------------------------------------------------------------------------
mkdir -p functions/hid.usb0
echo 1 > functions/hid.usb0/protocol
echo 1 > functions/hid.usb0/subclass
echo 8 > functions/hid.usb0/report_length

echo -ne '\x05\x01\x09\x06\xa1\x01\x05\x07\x19\xe0\x29\xe7\x15\x00\x25\x01\x75\x01\x95\x08\x81\x02\x95\x01\x75\x08\x81\x03\x95\x05\x75\x01\x05\x08\x19\x01\x29\x05\x91\x02\x95\x01\x75\x03\x91\x03\x95\x06\x75\x08\x15\x00\x25\x65\x05\x07\x19\x00\x29\x65\x81\x00\xc0' \
    > functions/hid.usb0/report_desc

# ------------------------------------------------------------------------------
# Funkcja 2: Dwukierunkowy kanał sterujący CDC-ACM (/dev/ttyGS0)
# ------------------------------------------------------------------------------
mkdir -p functions/acm.usb0

ln -s functions/hid.usb0 configs/c.1/
ln -s functions/acm.usb0 configs/c.1/

# Aktywacja kontrolera UDC
UDC_NAME="$(ls /sys/class/udc | head -n 1)"
if [ -z "${UDC_NAME}" ]; then
    echo "BŁĄD: Nie znaleziono kontrolera UDC (sprawdź dtoverlay=dwc2,dr_mode=peripheral)." >&2
    exit 1
fi
echo "${UDC_NAME}" > UDC

# Oczekiwanie na utworzenie węzłów /dev/hidg0 i /dev/ttyGS0 przez udev
udevadm settle -t 5 || true
chmod 660 /dev/hidg0 /dev/ttyGS0 2>/dev/null || true

echo "USB Composite Gadget aktywowany na ${UDC_NAME}: /dev/hidg0 (HID) + /dev/ttyGS0 (CDC-ACM)"