# Atak i obrona biometrii dynamiki naciśnięć klawiszy

Repozytorium zawiera kod źródłowy, skrypty konfiguracyjne oraz narzędzia analityczne opracowane w ramach pracy dyplomowej inżynierskiej zrealizowanej na **Politechnice Wrocławskiej**.
Celem tego repozytorium jest stworzenie stanowiska badawczego do analizy biometri bechawioralnej rytmiki wciśnięć klawiszy.

System realizuje trzy powiązane etapy badawczo-implementacyjne:

![Etapy pracy badawczej](./assets/stages_of_work.png)

- **Etap 1 - Tworzenie i ewaluacja modeli weryfikacyjnych:** Rodzina jednowymiarowych sieci splotowych (1D-CNN) uczonych metrycznie na zbiorze *Aalto University 136M Keystrokes Dataset*. Ekstraktor przekształca sekwencje cech czasowych `{HT, UD, DD}` oraz kodów klawiszy w znormalizowane w normie L2 wektory osadzeń, umożliwiając weryfikację w paradygmacie zbioru otwartego.
- **Etap 2 - Zautomatyzowany atak i ocena odporności:** Stanowisko badawcze oparte na mikrokomputerze Raspberry Pi 4B pracującym w trybie USB Composite Gadget. Na podstawie próbek ofiary system buduje statystyczny profil rytmiki pisania, wstrzykuje raporty USB w czasie rzeczywistym do stacji roboczej Windows 11.
- **Etap 3 - Implementacja mechanizmu obronnego:** Odwracalne maskowanie opóźnień zdarzeń klawiszowych realizowane przez przekaźnik na Raspberry Pi 4B z bezkumulacyjną kolejką FIFO
---

W kontekście architektury sprzętowej niniejszej pracy należy odróżnić dwa podejścia, ponieważ
**są one realizowane tym samym urządzeniem**:
 - **Hardware-in-the-Loop (HIL)**, oznaczające stanowisko wstrzykujące wygenerowane
zdarzenia klawiszowe w celu testowania odporności systemu na atak spoofing,
 - **Hardware-in-the-Middle (HitM)**, odnoszące się do urządzenia pośredniczącego w
torze między klawiaturą a komputerem w celu ochrony użytkownika.

![Diagram dżądzeń](./assets/hardware_diagram.png)

## Struktura

- `verification_model/`: przygotowanie danych, trening, analiza, rejestracja i serwer weryfikacyjny.
- `spoofing_evaluation/`: profile napastnika i ewaluacja HIL.
- `timing_protection/`: pomiary PUF, ślepy przekaźnik i analiza obrony.
- `experiments/`: orkiestratory eksperymentów; `hardware/`: oprogramowanie Raspberry Pi i ESP32.
- `config/` i `shared_logic/`: konfiguracja oraz wspólne moduły. Opis plików znajduje się w `FILE_ANALYSIS.md`.
- `data/` i `results/`: lokalne dane i wyniki, domyślnie wyłączone z Git.

## Instalacja

Wymagany jest Python 3.10 lub nowszy. Na stacji roboczej, w aktywnym środowisku wirtualnym:

```bash
python -m pip install -r requirements-host.txt
python -m pip install -e .
python -m pytest
```

Na Raspberry Pi należy sklonować identyczną wersję całego repozytorium i utworzyć środowisko `.venv` w jego katalogu:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-pi.txt
.venv/bin/python -m pip install -e .
```

Raspberry Pi 4B wymaga konfiguracji DWC2 w trybie peryferyjnym oraz podłączenia portu USB-C do hosta. Testy PUF wymagają ESP32 i możliwości zwarcia GPIO4 do GND podczas zaufanej rejestracji. Zestaw HIL wymaga skonfigurowanego bezinteraktywnego SSH oraz dostępu do urządzeń HID i portów szeregowych.

## Konfiguracja i dane

Domyślne ścieżki i parametry znajdują się w `config/__init__.py`; można je nadpisać zmiennymi `KDB_*`. Ścieżki względne są rozwiązywane względem `KDB_PROJECT_ROOT`, który domyślnie wskazuje katalog repozytorium.

| Zmienna | Domyślna lokalizacja |
| --- | --- |
| `KDB_KEYSTROKE_DATA_DIR` | `data/raw_aalto/` |
| `KDB_EMBEDDING_DATA_DIR` | `data/processed_tensors/` |
| `KDB_MODEL_DIR` | `results/models/` |
| `KDB_ANALYSIS_RESULTS_DIR` | `results/analysis_stage1/` |
| `KDB_ATTACK_RESULTS_DIR` | `results/hil_campaigns/` |
| `KDB_OFFLINE_RESULTS_DIR` | `results/offline_5000u/` |
| `KDB_PUF_CHARACTERIZATION_DIR` | `results/puf_characterization/` |
| `KDB_CENTROID_PATH` | `results/enrolled_templates/centroid_u0.npy` |
| `KDB_DEVICE_REGISTRY_PATH` | `results/private/device_registry.json` |
| `KDB_PUF_RESULTS_DIR` | `results/private/live_traces/` |
| `KDB_PI_REPO_DIR` | `/home/pi/Spoofing-and-Anonymizing-Keystroke-Dynamics-Biometrics` |

Pozostałe nadpisania, w tym `KDB_TRAIN_DATA_PATH`, `KDB_VALIDATION_DATA_PATH`, `KDB_EVALUATION_DATA_PATH`, `KDB_META_PATH`, ścieżki skryptów, `KDB_OVERRIDE_FILE`, `KDB_REGISTRY_FILE` i `KDB_MASTER_RESULTS_CSV`, są zdefiniowane w `config/__init__.py`. Zbiór Aalto należy umieścić w `data/raw_aalto/`. Wzorce, ślady i rejestr PUF zawierają dane wrażliwe i nie powinny być publikowane.

Pliki `config/presets/` opisują parametry eksperymentów z pracy; nie są automatycznie wczytywane przez orkiestratory. Przed uruchomieniem należy jawnie dobrać model, argumenty i ziarna.

## Uruchamianie

```bash
python -m verification_model.step1_prepare_dataset
python -m experiments.run_model_sweep
python -m verification_model.step3_analyze_sweep --help
python -m spoofing_evaluation.prepare_hil_campaign --model results/models/encoder_ID.keras --output manifest.json
python -m experiments.run_hil_campaign --config manifest.json --pi-ssh pi@raspberrypi --host-ip 192.0.2.1
python -m experiments.run_large_scale_offline_eval --models results/models/encoder_ID.keras --num-users 5000 --deltas 0 30 45 60 75 90 100 110 120 130 140 --out-dir results/offline_new
```

Zastąp `ID`, adres hosta i nazwę Raspberry Pi wartościami właściwymi dla stanowiska. Każdy punkt wejścia udostępnia `--help`. Przełącznik `--with-hitm-defense` dodaje próby obronne do macierzy HIL; amplitudy określa `--hitm-deltas`. Ewaluacja offline wymaga nowego katalogu wyjściowego, jeśli istnieją już pliki wynikowe.

## Usługi Raspberry Pi

Obie jednostki systemd korzystają z repozytorium wskazanego przez `KDB_PI_REPO_DIR` i środowiska `.venv` wewnątrz niego. Domyślną ścieżkę można nadpisać w `/etc/default/keystroke-biometrics`, np. `KDB_PI_REPO_DIR=/opt/keystroke-biometrics`. Ta sama wartość zmiennej na stacji roboczej określa domyślną ścieżkę skryptu wstrzykującego przez SSH.

```bash
sudo systemctl link "$PWD/hardware/raspberry_pi/usb_gadget/pi-usb-gadget.service"
sudo systemctl link "$PWD/hardware/raspberry_pi/hitm_relay/pi-hitm-relay.service"
sudo systemctl daemon-reload
sudo systemctl enable --now pi-usb-gadget.service pi-hitm-relay.service
```

Komendy należy wykonać z katalogu repozytorium na Raspberry Pi. Przeniesienie plików w repozytorium nie aktualizuje działającego stanowiska; konfigurację i działanie usług należy zweryfikować na sprzęcie.