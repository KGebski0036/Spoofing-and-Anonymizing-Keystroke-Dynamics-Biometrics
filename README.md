# Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics
Spoofing and Anonymizing Keystroke Dynamics Biometrics Using a Raspberry Pi USB Gadget and Physical Unclonable Functions

# Przygotowanie urządzenia pośredniczącego z wykorzystaniem Raspberry Pi
Przygotowanie środowiska rozpoczęto od zainstalowania Rasberry Pi OS Lite na Rasberry Pi 4b zgodnie z oficjalną [d1](https://www.raspberrypi.com/documentation/computers/os.html). Następnie po podstawowej konfguracji systemu rozpoczęto pracę nad konfiguracją urządzenia jako USB Gadget/OTG.

## Konfiguracja Raspberry jako USB Gadget/OTG
Pierwszym krokiem pozwalającym raspberry Pi działać jako klawiatura jest ustawienie portu USB C w tryb peryferyjny dodając do konfiguracji systemu w `/boot/firmware/config.txt` dodając `dtoverlay=dwc2,dr_mode=peripheral` oznacza to dodanie do Device Tree Overlay alternatywny układ kontrolera DesignWare USB2.0 oraz wymuszenie pracy jako urządzenie peryferyjne. [d2](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009276-WP-1-Using%20OTG%20mode%20on%20Raspberry%20Pi%20SBCs.pdf?utm_source=kapa#page=7). Następnie w pliku `/boot/firmware/cmdline.txt` musimy załadować modułu dwc2 do obsługi kontrolera wyjścia USB oraz libcomposite do tworzenia wirtualnej klawiatury (dodanie modules-load=dwc2,libcomposite). Po restarcie urządzenia można zaobserwować utworzenia katalogu `/sys/kernel/config/usb_gadget/`.

Kolejnym krokiem jest utworzenie skryptu konfigurującego port jako klawiaturę używając ConfigFS w folderze `/usr/local/bin/`. Używając [d3](https://github.com/torvalds/linux/blob/master/Documentation/usb/gadget_configfs.rst), [d4](http://github.com/torvalds/linux/blob/master/Documentation/usb/gadget_hid.rstDocumentation/usb/gadget_hid.rst), [d5](https://www.rmedgar.com/blog/using-rpi-zero-as-keyboard-setup-and-device-definition/) utworzono skrypt `usb_gadget.sh` który wykonuje następujące czynności przy uruchomieniu w celach konfiguracyjnych:
1. Tworzy katalog `rpi-keyboard` w `/sys/kernel/config/usb_gadget/`. Następne zdarzenia odbywają się relatywnie do tego katalogu.
2. Zgodnie z dokumentacją [d1] ustawia `idVendor` na kod odpowiadający *Linux Fundation*. `idProduct` czyli typ urządzenia jest ustawiany na kod odpowiadający urządzeniu wielofunkcyjnemu. Wersja urządzenia `bcdDevice` jest ustawiona na 1.0.0, a standard USB (`bcdUSB`) ustawiany na USB 2.0 zgodnie z kontrolerem `dwc2`.
3. Tworzone są katalogi `strings/0x409` gdzie kod ten oznacza jęzuk angielskim (en-US). W tym katalogu ustalane są ciągi znaków opisujące numer seryjny, nazwę producenta, nazwę produktu
4. Tworzona jest główna (`c.1`) konfiguracja urządzenia w języku angielskim. Natępnie ustawiane jest maksymalne natężenie, które zgodnie z maksymalnym natężeniem na USB 2.0 zostało ustawione na 500 mA. Jednak zgodnie z dokumentacją Rapberry Pi 4 wymaga ona 3A do stabilnej pracy co może prowadzić do niestabilnej pracy. Ustawienie to jednak nie jest zawsze respektowane przez urządzenia a samo urządzenie nie pracuje na za pełnym obciżeniu
5. Następnie następuje konfiguracja funkcji urządzenia jako Human Interface Device poprzez utworzenie `functions/hid.usb0`. Protokół `functions/hid.usb0/protocol` ustawiony na `1` oznacza klawiaturę, `subclass` ustawiony na `1` ustawia *Boot Interface Subclass* [d6](https://www.usb.org/sites/default/files/hid1_11.pdf). Następnie zgodnie ze standardem opisanym w [d6] `report_length` jest ustawiany na 8 bajtów
6. Ustawiono `report_desc` na wartość podaną jako przykład w programie [HID Descriptor Tool](https://usb.org/document-library/hid-descriptor-tool)
7. Zlinkowano funkcję klawiatury do głównego profilu oraz zapisano listę nazwy fizycznych układów które potrafią działać w trybie OTG (`/sys/class/udc`) do pliku UDC.
8. Na końcu utworzono serwis `/etc/systemd/system/usb-gadget.service` uruchamiający skrypt. Po uruchomieniu serwisu nowa podłączony komputer rozpoznał nową klawiaturę.

Ostarnim krokiem w konfiguracji Raspberry Pi jako pośrednika między klawiaturą a komputerem będzie stworzenie skryptu przekazującego wciśnięte klawisze do utworzonego w poprzednim kroku interfejsu (`relay.py`).
Skrypt napisano w wersji python 3.13.5, dodatkową zależnością jest `python3-evdev` którą zainstalowano w systemie.
1. Skrypt deklaruje mapowanie klawiszy oraz osobno klawiszy modyfikujących, plik urządzenia z którego będzie pobierać dane (weryfikacja i dopasowanie umożliwia wybranie użądzenia z listy `ls -l /dev/input/by-id/`) oraz pliku HID
2. Następuje weryfikacja wybranego urządzenia i przechwycenie go za pomocą `EVIOCGRAB`.
3. Blokowane jest też zamknięcie aplikacji przez kombinację Ctrl + C oraz dodawane jest zwolnienie `EVIOCGRAB` przy zamknięciu procesu
4. Następnie skrypt przekazuje zgodnie ze standardem (1 bajt klawiszy modyfikujących + 1 bajt pusty + 6 bajtów wciśniętych klawiszy) raport mapując przyciski z `evdev` na standard HID
5. Skrypt dodano jako serwis (`pi-keyboard.service`)
    