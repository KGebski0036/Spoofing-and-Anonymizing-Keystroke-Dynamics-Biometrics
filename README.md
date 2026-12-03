# Spoofing i anonimizacja biometrii dynamiki pisania

Repozytorium zawiera kod, konfiguracje i narzędzia badawcze rozwijane w ramach pracy dyplomowej inżynierskiej na Politechnice Wrocławskiej. Projekt bada, czy rytmika naciskania klawiszy może być wykorzystana do weryfikacji użytkownika, jak skutecznie można ją odtworzyć podczas ataku ze sprzętem USB HID oraz czy odwracalne maskowanie czasu może ograniczyć ujawnianie profilu biometrycznego.

System składa się z trzech etapów:

1. uczenia i oceny otwartego modelu weryfikacji opartego na osadzeniach 1D-CNN;
2. ataku **Hardware-in-the-Loop (HIL)** przez Raspberry Pi emulujący klawiaturę USB HID;
3. ochrony **Hardware-in-the-Middle (HitM)** przez Raspberry Pi przekazujący fizyczną klawiaturę do komputera i odwracalnie maskujący czas zdarzeń z użyciem Weak SRAM-PUF na ESP32.

![Etapy pracy badawczej](assets/stages_of_work.png)

> [!IMPORTANT]
> W projekcie ten sam Raspberry Pi realizuje dwa różne role. W wariancie HIL Pi generuje przebieg klawiszy i wysyła go przez `/dev/hidg0`. W wariancie HitM fizyczna klawiatura jest czytana przez `evdev`, a raporty są przekazywane z kontrolowanym opóźnieniem do `/dev/hidg0`.

![Architektura stanowiska](assets/hardware_diagram.png)

## Spis treści

- [Technologie](#technologie)
- [Struktura repozytorium](#struktura-repozytorium)
- [Wspólne przygotowanie stanowiska](#wspólne-przygotowanie-stanowiska)
- [Etap 1: model weryfikacyjny](#etap-1-model-weryfikacyjny)
- [Etap 2: atak HIL](#etap-2-atak-hil)
- [Etap 3: ochrona HitM-PUF](#etap-3-ochrona-hitm-puf)
- [Walidacja offline na 5000 użytkownikach](#walidacja-offline-na-5000-użytkownikach)
- [Konfiguracja przez zmienne środowiskowe](#konfiguracja-przez-zmienne-środowiskowe)
- [Najważniejsze wyniki](#najważniejsze-wyniki)
- [Ograniczenia i znane blokery](#ograniczenia-i-znane-blokery)
- [Plan dalszych prac](#plan-dalszych-prac)

## Technologie


- Stacja weryfikacyjna: Windows 11.
- Urządzenie HIL/HitM: Raspberry Pi 4B, Raspberry Pi OS Lite 64-bit.

- Moduł bezpieczeństwa: ESP32-D0WD-V3, firmware Arduino/C++.


Plik zależności hosta to `requirements-host.txt`, a zestaw dla Raspberry Pi to `requirements-pi.txt`.

`pyproject.toml` instaluje lokalne pakiety w trybie edytowalnym.

## Struktura repozytorium

| Katalog | Zawartość |
| --- | --- |
| `verification_model/` | przygotowanie danych Aalto, trening, analiza modelu, rejestracja użytkownika, serwer weryfikacyjny |
| `spoofing_evaluation/` | kalibracja manifestu HIL, profil napastnika, analiza śladów sprzętowych |
| `timing_protection/` | pomiar SRAM-PUF, ślepy relacyjny klient Windows, wykresy walidacji offline |
| `experiments/` | główne orkiestratory sweepu, kampanii HIL/HitM i walidacji offline |
| `hardware/raspberry_pi/` | skrypt ConfigFS, usługi systemd, wstrzykiwanie USB HID i przekaźnik klawiatury |
| `hardware/esp32/` | firmware Weak SRAM-PUF i sesyjnego protokołu sterowania |
| `config/` | domyślne parametry, ścieżki i deskryptywne presety pracy |
| `shared_logic/` | wspólne warstwy Keras, cechy czasu, HID, maskowanie, metryki i wizualizacje |
| `data/` | lokalny zbiór Aalto i wygenerowane tensory |
| `results/` | modele, metadane, ślady, raporty i wykresy |
| `tests/` | testy automatyczne |

Pliki w `config/presets/` dokumentują konfiguracje pracy. Aktualne orkiestratory **nie wczytują ich automatycznie**; parametry należy przekazać odpowiednimi argumentami CLI lub pozostawić takie jak w siatce `run_model_sweep.py`. Pierwotna, szeroka siatka jest zapisana w `config/presets/thesis_model_sweep_original.json`.

## Wspólne przygotowanie stanowiska

### 1. Klonowanie repozytorium

Na hoście i Raspberry Pi sklonuj tę samą wersję repozytorium:

```bash
git clone git@github.com:KGebski0036/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics.git
cd Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics
```

Jeśli SSH do GitHub nie jest skonfigurowane:

```bash
git clone https://github.com/KGebski0036/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics.git
```

### 2. Środowisko hosta Windows

Z PowerShell w katalogu repozytorium:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-host.txt
python -m pip install -e .
python -m pytest -q
```

Jeżeli polityka PowerShell blokuje aktywację, uruchom polecenia bez niej przez:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-host.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

### 3. Pobranie zbioru Aalto (około 1 godziny)

Zbiór jest używany tylko po stronie hosta. Archiwum zawiera dane wielu użytkowników.

```powershell
New-Item -ItemType Directory -Force data\raw_aalto | Out-Null
curl.exe -L "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip" -o Keystrokes.zip
tar.exe -xf Keystrokes.zip -C data\raw_aalto
```

Po rozpakowaniu pliki uczestników muszą mieć postać:

```text
data/raw_aalto/*_keystrokes.txt
```

Archiwum utworzy dodatkowy katalog `Keystrokes/files`, i należy przenieś jego zawartość:

```powershell
Move-Item data\raw_aalto\Keystrokes\files\*.txt data\raw_aalto\
Remove-Item data\raw_aalto\Keystrokes -Recurse
Remove-Item Keystrokes.zip
```

### 4. Weryfikacja interfejsów CLI


```powershell
python -m verification_model.step1_prepare_dataset --help
python -m verification_model.step2_train_model --help
python -m verification_model.step3_analyze_sweep --help
python -m experiments.run_hil_campaign --help
python -m experiments.run_large_scale_offline_eval --help
```

## Etap 1: model weryfikacyjny

### Cel i metoda

Etap 1 buduje model weryfikacji w paradygmacie **open set**: użytkownicy użyci do testu nie występują podczas treningu. Model nie zwraca nazwy klasy jako finalnej decyzji; tymczasowy klasyfikator CosFace służy do uczenia ekstraktora, a finalny wynik pochodzi z podobieństwa kosinusowego do centroidu użytkownika.

Dla każdego zdarzenia wyznaczane są:

- **HT / hold time**: czas między naciśnięciem i zwolnieniem;
- **UD / up-down flight**: czas od zwolnienia poprzedniego do naciśnięcia następnego klawisza;
- **DD / down-down**: czas między kolejnymi naciśnięciami.

Przetwarzanie:

1. obcinanie zakresu wartości;
2. transformacja `ln(1+x)`;
3. kod klawisza przesunięty o jeden, ponieważ `0` oznacza padding;
4. padding do stałej długości;
5. Z-score liczony wyłącznie na danych treningowych;
6. embedding 16-wymiarowy dla kodu klawisza;
7. trzy warstwy `Conv1D`: 64/128/128 filtrów;
8. `Layer Normalization`, ReLU i maskowane łączenie średniej oraz maksimum;
9. `Dropout(0.3)` i liniowa projekcja do embeddingu 64, 128 albo 256 wymiarów;
10. normalizacja L2 i podobieństwo kosinusowe.

### Wykonanie przeszukiwania siatki paramerów

Przed treningiem dane surowe muszą znajdować się w `data/raw_aalto/`, a środowisko hosta musi być aktywne.



Obecny, zawężony sweep:

```powershell
python -m experiments.run_model_sweep
```

Obecny sweep uruchamia 9 konfiguracji: kombinacje `MAX_SECTION_LEN` 60/80/100 i `EMBEDDING_DIM` 64/128/256, przy stałych wartościach pozostałych parametrów. To nie jest pierwotna, pełna siatka eksperymentu: obecne konfiguracje zostały wybrane po analizie wcześniejszego, szerszego sweepu.

Sweep automatycznie dla każdej konfiguracji:

1. tworzy plik nadpisujący konfigurację,
2. przygotowuje dane,
3. uruchamia trening i ewaluację na walidacji,
4. zapisuje model, metadane, konfigurację i krzywe,
5. rejestruje zakończone konfiguracje w `results/models/sweep_registry.json`.

Po przerwaniu można uruchomić ten sam sweep ponownie. Zakończone konfiguracje są pomijane.

### Pierwotna siatka obejmowała:

| Parametr | Wartości obecnej siatki | Znaczenie |
| --- | --- | --- |
| `MAX_SECTION_LEN` | 60, 80, 100 | maksymalna liczba zdarzeń w oknie |
| `EMBEDDING_DIM` | 64, 128, 256 | wymiar wyniku enkodera |
| `TRAIN_USERS` | 5_000, 15_000, 30_000 | użytkownicy treningowi |
| `EVAL_USERS` | 400 | 200 walidacyjnych i 200 testowych |
| `EPOCHS` | 30, 40 | maksymalna liczba epok |
| `COSINE_SCALE` | 15.0, 30.0 | skala CosFace |
| `COSINE_MARGIN` | 0.1, 0.2 | margines CosFace |
| `MIN_SECTION_KEYSTROKES` | 10 | minimalna liczba zdarzeń w sekcji |
| `ENROLLMENT_SIZE` | 8 | sekcje użyte do jednego centroidu |
| `ENROLL_SIZES_TO_TEST` | 1, 3, 5, 8 | liczby sekcji oceniane podczas sweepu |


Iloczyn tych zakresów to **216 konfiguracji**. Pełny sweep jest znacznie większym zadaniem niż obecny sweep dziewięciu modeli.

**Zalecane jest używanie obecnego, zawężonego sweepu**, zamiast ponownego uruchamiania wszystkich 216 konfiguracji, jeżeli celem badań nie jest znalezienie bardziej optymalnego modelu.

### Parametry obecnego sweepu

| Parametr | Wartości obecnej siatki | Znaczenie |
| --- | --- | --- |
| `MAX_SECTION_LEN` | 60, 80, 100 | maksymalna liczba zdarzeń w oknie |
| `EMBEDDING_DIM` | 64, 128, 256 | wymiar wyniku enkodera |
| `TRAIN_USERS` | 30000 | użytkownicy treningowi |
| `EVAL_USERS` | 400 | 200 walidacyjnych i 200 testowych |
| `EPOCHS` | 40 | maksymalna liczba epok |
| `COSINE_SCALE` | 15.0 | skala CosFace |
| `COSINE_MARGIN` | 0.1 | margines CosFace |
| `MIN_SECTION_KEYSTROKES` | 10 | minimalna liczba zdarzeń w sekcji |
| `ENROLLMENT_SIZE` | 8 | sekcje użyte do jednego centroidu |
| `ENROLL_SIZES_TO_TEST` | 1, 3, 5, 8 | liczby sekcji oceniane podczas sweepu |

Preset `config/presets/thesis_model_sweep.json` opisuje obecną, zawężoną siatkę.

### Analiza sweepu

```powershell
python -m verification_model.step3_analyze_sweep `
  --csv results\models\sweep_master_results.csv `
  --curves-dir results\models `
  --output-dir results\analysis_stage1 `
  --eval-set eval_val `
  --enroll 5 `
  --metric eer `
  --top 9
```

Parametry:

- `--eval-set`: `eval_val` do wyboru modelu albo `eval_test`;
- `--enroll`: liczba sekcji rejestracyjnych używanych do rankingu;
- `--metric`: `eer`, `top1`, `top5`, `top10`, `frr_at_far_1pct`, `frr_at_far_0_1pct` lub `auc`;
- `--top`: liczba konfiguracji użyta na szczegółowych wykresach.

Wyniki obejmują CSV z rankingiem, punkty operacyjne, podsumowanie per użytkownik i wykresy PNG.

### Trening pojedynczego modelu

Używane są wartości z `config/__init__.py`

Przygotowanie danych:

```powershell
python -m verification_model.step1_prepare_dataset
```

Gdy dane są już przygotowane:

```powershell
python -m verification_model.step2_train_model `
  --output results\models\encoder_custom.keras `
  --split val
```

Ponowna ocena zapisanego modelu wymaga zgodnego `config_<ID>.json` obok `encoder_<ID>.keras`:

```powershell
python -m verification_model.step2_train_model `
  --encoder results\models\encoder_1bdc3bf8de73.keras `
  --split test
```

Model referencyjny w pracy: `MAX_SECTION_LEN=100`, `EMBEDDING_DIM=64`, artefakt `encoder_1bdc3bf8de73.keras`.

## Etap 2: atak HIL

### Przygotowanie Raspberry Pi

Na Pi zainstaluj Python, zależności i lokalny pakiet:

```bash
sudo apt update
sudo apt install -y python3 python3-venv git openssh-client
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-pi.txt
.venv/bin/python -m pip install -e .
```

Włącz tryb urządzenia DWC2 i moduł `libcomposite`. Na Raspberry Pi 4B typowa konfiguracja wymaga dopisania do `/boot/firmware/config.txt` albo starszego `/boot/config.txt`:

```ini
dtoverlay=dwc2,dr_mode=peripheral
```

Przy starcie uruchom `dwc2`; zależnie od obrazu można dodać go do `/etc/modules`. Po zmianie uruchom:

```bash
sudo reboot
```

Po ponownym uruchomieniu sprawdź, czy kontroler UDC jest dostępny:

```bash
ls /sys/class/udc
```

Następnie skonfiguruj USB Composite Gadget i usługę HitM:

```bash
sudo systemctl link "$PWD/hardware/raspberry_pi/usb_gadget/pi-usb-gadget.service"
sudo systemctl link "$PWD/hardware/raspberry_pi/hitm_relay/pi-hitm-relay.service"
sudo systemctl daemon-reload
sudo systemctl enable --now pi-usb-gadget.service
```

Sprawdzenie urządzeń, należy nadać pliką odpowiednie uprawnienia tak aby użytkownik który jest podawany w etapie HIL miał do nich dostęp:

```bash
sudo systemctl status pi-usb-gadget.service
ls -l /dev/hidg0 /dev/ttyGS0
```

### Sieć i SSH

Orkiestrator hosta wymaga:

- działającego logowania `ssh` w trybie `BatchMode=yes`, poprzez przez klucz (jest to wymagane przez orkiestratory);
- osiągalności hosta Windows z Raspberry Pi pod adresem IPv4;
- otwartego portu TCP `65432` w zaporze Windows;
- portu `65433` dodatkowo dla sesji HitM.

Przetestuj połączenie:

```powershell
ssh <user_name>@<raspberrypi_ip>
```

### Przygotowanie manifestu

Model musi być wcześniej wytrenowany i posiadać zgodny `meta_<ID>.joblib`. Manifest automatycznie:

- wybiera 40 użytkowników do kalibracji i 20 celów;
- wyznacza próg EER na osobnych użytkownikach walidacyjnych;
- zapisuje skróty SHA-256 modelu, metadanych i danych;
- zapisuje frazy, ziarna i liczbę sekcji enrollmentu.

```powershell
python -m spoofing_evaluation.prepare_hil_campaign `
  --model results\models\encoder_1bdc3bf8de73.keras `
  --output results\hil_campaigns\manifest_100_64.json
```

Powtórz z innym `--output` dla wariantów 60/64 i 100/256.

Manifest wykorzystuje `open(..., "x")`, więc ścieżka wyjściowa nie może już istnieć.

### Pilot techniczny

Najpierw uruchom małą liczbę prób:

```powershell
python -m experiments.run_hil_campaign `
  --config results\hil_campaigns\manifest_100_64.json `
  --pi-ssh pi@raspberrypi `
  --host-ip 192.168.1.50 `
  --max-users 2 `
  --max-phrases 1 `
  --max-seeds 1
```

Najważniejsze parametry:

| Parametr | Znaczenie |
| --- | --- |
| `--pi-ssh` | host SSH Raspberry Pi |
| `--host-ip` | adres IPv4 Windows osiągalny z Pi |
| `--pi-script` | ścieżka POSIX do `inject_usb_keystrokes.py`; domyślnie wyliczana z `KDB_PI_REPO_DIR` |
| `--pi-data-dir` | prywatny katalog danych na Pi; domyślnie obok repozytorium |
| `--max-users` | ograniczenie celów; minimum 2 |
| `--max-phrases` | ograniczenie liczby fraz |
| `--max-seeds` | ograniczenie powtórzeń |
| `--max-trials` | pilotażowy limit pierwszych prób |
| `--max-other-users` | liczba prób innych użytkowników przypisana do celu |

### Pełna kampania HIL

```powershell
python -m experiments.run_hil_campaign `
  --config results\hil_campaigns\manifest_100_64.json `
  --pi-ssh pi@raspberrypi `
  --host-ip 192.168.1.50
```

Dla każdej próby orkiestrator:

1. buduje profil napastnika z sekcji nieużytych do enrollmentu;
2. generuje centroid z 8 sekcji celu;
3. uruchamia `verification_server.py` na Windows;
4. wysyła profil i harmonogram na Pi;
5. uruchamia `inject_usb_keystrokes.py` przez SSH;
6. zapisuje ślad nadawcy i odbiorcy;
7. porównuje zamierzone i przechwycone czasy oraz similarity score.

Warunki bazowe:

- `genuine_playback`: odtworzenie rzeczywistych danych celu;
- `target_profile`: profil celowany;
- `other_user`: próba innego użytkownika;
- `dumb_bot`: stałe czasy hold/flight.

### Analiza wyników

```powershell
python -m spoofing_evaluation.analyze_hil_campaign `
  --results-dir results\hil_campaigns `
  --output-dir results\hil_campaigns\analysis
```

Analizator łączy wszystkie katalogi `run-*`, tworzy `trials_aggregated.csv`, `condition_summary.csv` i wykresy `01-04`. `score_delta` oznacza zmianę similarity między zamierzoną i odebraną sekwencją; nie jest to bezwzględne opóźnienie między zegarami dwóch urządzeń.

## Etap 3: ochrona HitM-PUF

Etap 3 zapewnia, że obserwator na hoście widzi zamaskowany strumień czasowy, natomiast host wyposażony w klucz sesyjny może odtworzyć oryginalne znaczniki czasowe przed weryfikacją.

### Kolejka maskująca

Opóźnienie każdego raportu jest determinowane przez HMAC-SHA-256 z kluczem sesji:

```text
delta_k = HMAC(K_mask, "MASK-v1" || window_id || event_index)
t'_k = max(t_k + delta_k, t'_(k-1) + 1 ms)
```

`delta_k` mieści się w zakresie `0..delta_max`. Kolejność naciśnięć i zwolnień jest zachowywana.

Tryby przekaźnika:

- **AUTONOMOUS**: lokalny losowy klucz, używany gdy nie ma sesji z serwerem;
- **SYNCED**: klucz wyprowadzony z PUF i podzielony z hostem;
- tryb przezroczysty: `delta_max=0`, dla testów czystej rytmiki pisania.

### Instalacja Raspberry Pi

Wykonaj przygotowanie z etapu 2, następnie ustaw właściwe ścieżki urządzeń przez `/etc/default/keystroke-biometrics`, np.:

```ini
KDB_PI_REPO_DIR=/home/pi/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics
HITM_KBD_DEV=/dev/input/by-id/<nazwa_klawiatury>
HITM_HID_PATH=/dev/hidg0
HITM_CDC_PATH=/dev/ttyGS0
HITM_ESP32_UART=/dev/ttyUSB0
HITM_ESP32_BAUD=115200
HITM_DEFAULT_DELTA_MAX_MS=45
HITM_MAX_DELTA_MS_CAP=120
```

Znajdź rzeczywisty plik klawiatury:

```bash
ls -l /dev/input/by-id/
```

Uruchom usługi:

```bash
sudo systemctl enable --now pi-usb-gadget.service pi-hitm-relay.service
sudo systemctl restart pi-hitm-relay.service
journalctl -u pi-hitm-relay.service -f
```

### Budowanie firmware ESP32

Plik firmware wskazuje następujące polecenie Arduino CLI:

```bash
arduino-cli core update-index
arduino-cli core install esp32:esp32
arduino-cli compile --fqbn esp32:esp32:esp32 hardware/esp32/esp32_hitm_puf
arduino-cli upload -p COM5 --fqbn esp32:esp32:esp32 hardware/esp32/esp32_hitm_puf
```

Na Linuxie port może mieć postać `/dev/ttyUSB0`; na Windows `COM5` należy zastąpić właściwym portem.

Firmware domyślnie używa USB-UART. Dla bezpośredniego połączenia GPIO/Raspberry Pi można ustawić `USE_UART2=true` i użyć pinów RX16/TX17 w `.ino`.

### Bezpieczny enrollment PUF

`K_PUF`, `K_auth` i `K_ctrl` pozostają na ESP32 podczas normalnej pracy. Eksport `K_PUF` jest dozwolony tylko z trybu laboratoryjnego, gdy `PROVISION_PIN` GPIO4 jest zwarty do masy.

1. Odłącz ESP32 od zasilania, aby ustalić zimny start.
2. Zewrzyj GPIO4 do GND.
3. Podłącz moduł i otwórz UART 115200.
4. Wyślij:

```json
{"type":"ENROLL"}
```

5. Zapisz 64-znakową wartość `k_puf` z odpowiedzi `ENROLL_OK`.
6. Odłącz GPIO4 od GND.

Następnie na zaufanym hoście Windows zarejestruj klucz:

```powershell
python -m verification_model.verification_server `
  --provision-device esp32-hitm-01 `
  --provision-key-hex <64-HEX-K_PUF> `
  --user 0
```

Rejestr jest zapisywany w `results/private/device_registry.json` z uprawnieniami `0600`. Nie umieszczaj go w repozytorium ani w archiwum wyników publicznych. `PROVISION_PIN` powinien być niedostępny dla użytkownika po zakończeniu enrollmentu.

### Charakterystyka PUF

Pomiar wymaga fizycznego odłączania ESP32 między cold startami i black-boxowego testu bramki GPIO4:

```powershell
python -m timing_protection.measure_sram_puf `
  --trials 10 `
  --devices 3 `
  --port auto `
  --cooldown 5 `
  --output results\puf_characterization\puf_benchmark_results.json
```

Parametry:

- `--trials`: liczba zimnych startów na urządzenie;
- `--devices`: liczba testowanych ESP32;
- `--cooldown`: czas rozładowania RTC SRAM po odłączeniu;
- `--port auto`: automatyczne wykrywanie CP210x, CH340, FTDI i natywnych portów Espressif;
- `--output`: przyrostowo zapisywany raport JSON.

### Test HitM z kampanią sprzętową

Po przygotowaniu PUF i rejestru uruchom próbę z defense:

```powershell
python -m experiments.run_hil_campaign `
  --config results\hil_campaigns\manifest_100_64.json `
  --pi-ssh pi@raspberrypi `
  --host-ip 192.168.1.50 `
  --max-users 2 `
  --max-phrases 1 `
  --max-seeds 1 `
  --with-hitm-defense `
  --hitm-deltas 30 45 60 90 `
  --hitm-device-id esp32-hitm-01
```

Orkiestrator uruchamia na hoście również `blind_relay_client.py`; jawnie można wskazać:

- `--hitm-com-port COM5`;
- `--hitm-control-port 65433`;
- `--hitm-esp32-uart /dev/ttyUSB0`;
- `--hitm-cdc-path /dev/ttyGS0`.

W trakcie prób usługa `pi-hitm-relay.service` jest zatrzymywana, ponieważ Pi używa wtedy wstrzykiwacza HIL ze swoim mostem UART/CDC. Po kampanii orkiestrator próbuje ją ponownie uruchomić.

### Test z fizyczną klawiaturą

Do ciągłej weryfikacji rzeczywistych zdarzeń potrzebne są:

- uruchomiony `pi-hitm-relay.service`;
- centroid użytkownika;
- manifest zgodny z modelem;
- dwukierunkowy kanał CDC-ACM.

Najpierw utwórz centroid:

```powershell
python -m verification_model.enroll_user `
  --user 46 `
  --model results\models\encoder_1bdc3bf8de73.keras `
  --output results\enrolled_templates\centroid_u46.npy
```

W jednym terminalu uruchom ślepy przekaźnik CDC:

```powershell
python -m timing_protection.blind_relay_client `
  --server-host 127.0.0.1 `
  --control-port 65433 `
  --com-port COM5
```

W drugim terminalu uruchom serwer weryfikacyjny:

```powershell
python -m verification_model.verification_server `
  --config results\hil_campaigns\manifest_100_64.json `
  --model results\models\encoder_1bdc3bf8de73.keras `
  --centroid results\enrolled_templates\centroid_u46.npy `
  --user 46 `
  --hitm-enabled `
  --device-id esp32-hitm-01 `
  --delta-max-ms 90 `
  --control-port 65433 `
  --live-hitm `
  --live-windows 1
```

Po zakończeniu w logach pojawiają się score przed i po odmaskowaniu oraz statystyki kolejki.

## Walidacja offline na 5000 użytkownikach

Walidacja offline nie wymaga Raspberry Pi ani ESP32. Wymaga jednak pełnego zbioru Aalto, metadanych `meta.joblib` odpowiadających modelom oraz co najmniej 8 sekcji enrollmentu i 4 dodatkowych sekcji dla każdego nowego użytkownika.

Najpierw wybierz trzy artefakty modeli, następnie:

```powershell
python -m experiments.run_large_scale_offline_eval `
  --models `
    results\models\encoder_1bdc3bf8de73.keras `
    results\models\encoder_ff25632779c2.keras `
    results\models\encoder_a14fdb0f365f.keras `
  --num-users 5000 `
  --deltas 0 30 45 60 75 90 100 110 120 130 140 `
  --seed 42 `
  --out-dir results\offline_5000u_new
```

Skrypt wybiera 5000 nowych użytkowników rozłącznych względem zbiorów treningowego, walidacyjnego i testowego. Próg EER jest kalibrowany wyłącznie na `eval_val`.

Eksperyment tworzy warunki:

- `genuine_raw`;
- `other_user_raw`;
- `dumb_bot`;
- `target_profile`;
- `target_profile_masked_<delta>ms`;
- `target_profile_adaptive_<delta>ms`;
- `genuine_hitm_unmasked_<delta>ms`;
- `genuine_hitm_masked_<delta>ms`.

Wyniki:

```powershell
python -m timing_protection.analyze_offline_defense `
  --summary-csv results\offline_5000u_new\offline_summary.csv `
  --trials-csv results\offline_5000u_new\offline_trials.csv `
  --output-dir results\offline_5000u_new\analysis_offline
```

Ten etap jest kosztowny obliczeniowo. Dla trzech modeli, 11 amplitud i 5000 użytkowników wygenerowano 675 000 prób. Skrypt nie nadpisuje istniejących `offline_trials.csv` i `offline_summary.csv`; wybierz nowy katalog lub jawnie zachowaj poprzedni wynik.

## Konfiguracja przez zmienne środowiskowe

Ścieżki są rozwiązywane względem `KDB_PROJECT_ROOT`, domyślnie katalogu repozytorium.

| Zmienna | Domyślna wartość |
| --- | --- |
| `KDB_KEYSTROKE_DATA_DIR` | `data/raw_aalto` |
| `KDB_EMBEDDING_DATA_DIR` | `data/processed_tensors` |
| `KDB_MODEL_DIR` | `results/models` |
| `KDB_ANALYSIS_RESULTS_DIR` | `results/analysis_stage1` |
| `KDB_ATTACK_RESULTS_DIR` | `results/hil_campaigns` |
| `KDB_OFFLINE_RESULTS_DIR` | `results/offline_5000u` |
| `KDB_PUF_CHARACTERIZATION_DIR` | `results/puf_characterization` |
| `KDB_CENTROID_PATH` | `results/enrolled_templates/centroid_u0.npy` |
| `KDB_DEVICE_REGISTRY_PATH` | `results/private/device_registry.json` |
| `KDB_PUF_RESULTS_DIR` | `results/private/live_traces` |
| `KDB_PI_REPO_DIR` | `/home/pi/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics` |

Przykład PowerShell:

```powershell
$env:KDB_KEYSTROKE_DATA_DIR = "D:\datasets\aalto\raw"
$env:KDB_MODEL_DIR = "D:\keystroke-results\models"
```

Przykład trwałej konfiguracji Raspberry Pi w `/etc/default/keystroke-biometrics`:

```bash
sudo tee /etc/default/keystroke-biometrics <<'EOF'
KDB_PI_REPO_DIR=/home/pi/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics
HITM_DEFAULT_DELTA_MAX_MS=45
HITM_MAX_DELTA_MS_CAP=120
EOF
sudo systemctl daemon-reload
```

## Najważniejsze wyniki

### Model weryfikacyjny

Referencyjny wariant 100/64 osiągnął w końcowej ocenie pracy:

| Metryka | Wynik |
| --- | ---: |
| EER | 1,62% |
| Top-1 | 88,97% |
| Top-5 | 98,38% |
| Top-10 | 99,44% |

Wynik nie oznacza, że model spełnia wymagania primary authenticator. Powinien być traktowany jako sygnał ryzyka lub element uwierzytelniania wieloskładnikowego.

### Atak HIL

| Model | Impostor Pass Rate |
| --- | ---: |
| 100/64 | 36,7% |
| 60/64 | 48,3% |
| 100/256 | 43,3% |

Dla modelu referencyjnego mediana `score_delta` była bliska zera, a 495 z 520 prób pozostało w zakresie ±0,01. Pokazuje to, że szkielet USB, raporty HID i harmonogram nie wprowadzały dużej systematycznej zmiany modelowego score; nie mierzy to jednak absolutnego opóźnienia między zegarami hosta i Pi.

### Jakość PUF

W pomiarach trzech modułów ESP32:

| Metryka | Wynik |
| --- | ---: |
| uniformity | 50,24% |
| uniqueness | 49,90% |
| średnie BER | 5,41% |
| rekonstrukcja klucza | 50/50 testów urządzenia docelowego |

### Kompromis obrona/użyteczność offline

Dla modelu 100/64:

| `delta_max` | użytownik po odmaskowaniu | atak nieadaptacyjny | atak adaptacyjny |
| ---: | ---: | ---: | ---: |
| 90 ms | 97,08% | 11,32% | 27,90% |
| 140 ms | 91,02% | 5,18% | 23,88% |

Profil adaptacyjny stosuje odszumianie estymujące i częściowo korygujące znaną maskę. Z tego powodu ograniczenie sukcesu ataku adaptacyjnego jest mniejsze niż dla ataku nieadaptacyjnego.

## Ograniczenia i znane blokery

- Zbadano tylko trzy moduły ESP32; to za mało do ogólnej charakterystyki procesu produkcyjnego.
- Nie przeprowadzono pełnego baseline'u z żywymi użytkownikami na tym samym stanowisku; główne wyniki bazują na zapisie Aalto i próbach syntetycznych.
- Dane Aalto są single-session, więc nie mierzą pełnej zmienności użytkownika między dniami, urządzeniami i stanowiskami.
- Minimalny odstęp 1 ms w FIFO może tworzyć kolizje i artefakty rozpoznawalne dla napastnika.
- Napastnik adaptacyjny potrafi częściowo odzyskać profil mimo maski.
- Pełnej kampanii HIL nie powtórzono po korekcie sortowania w `verification_server.prepare_input()`.
- Prototyp dwóch modułów ma odsłonięte UART między Pi i ESP32.
- Ramki `HANDSHAKE_REQ` i `END_SESSION` nie są w pełni uwierzytelnione. Przy niekontrolowanej wartości `delta_max=0` możliwy jest downgrade do trybu bez maskowania.
- Bieżący `setup_usb_gadget.sh` nie tworzy jawnie `functions/acm.usb0` przed dowiązaniem jej do konfiguracji. Na świeżej instalacji może być konieczne sprawdzenie skryptu ConfigFS i dodanie brakującego `mkdir -p functions/acm.usb0` przed linijką z `ln -s`.
- Ścieżka `HITM_KBD_DEV` w kodzie odpowiada konkretnemu odbiornikowi bezprzewodowemu z eksperymentu i prawie zawsze musi zostać zmieniona.
- TensorFlow, wielkość zbioru i 5000 użytkowników wymagają znacznej ilości pamięci RAM, dysku i czasu. Warto zacząć od pilota z ograniczeniem użytkowników, fraz i ziaren.
- Wrażliwe pliki, w tym registry PUF, surowe ślady i profile uczestników, muszą pozostać poza publicznym repozytorium.

## Plan dalszych prac

1. Uwierzytelnić cały protokół sterujący, szczególnie `HANDSHAKE_REQ` i `END_SESSION`, oraz uniemożliwić przejście do `delta_max=0`.
2. Szyfrować i uwierzytelniać korekcję kolizji kolejki przez CDC-ACM.
3. Zwiększyć liczbę testowanych ESP32 i poprawić stabilność oraz efektywność entropijną RFE.
4. Rotować klucze maskujące według domeny lub kontekstu aplikacji.
5. Zintegrować Raspberry Pi, ESP32 i USB Host/Device na jednym energooszczędnym MCU lub SoC.
6. Przeprowadzić badania z ochotnikami, wielosesyjne i międzyurządzeniowe.
7. Ocenić silniejsze ataki adaptacyjne i generatywne.
8. Zastąpić stałe okna krokiem weryfikacji strumieniowej.
