# Spoofing and Anonymizing Keystroke Dynamics Biometrics
Spoofing i anonimizacja biometrii dynamiki klawiatury z wykorzystaniem urządzenia Raspberry Pi USB Gadget i nieklonowalnych funkcji fizycznych (PUF).

Dokumentacja przedstawia proces powstawania pracy inżynierskiej na kierunku **Cyberbezpieczeństwo** zaliczanego na **Politechnice Wrocławskiej**.

```mermaid
flowchart LR
    KB["Klawiatura USB"]

    subgraph RPi ["Raspberry Pi 4B (Hardware-in-the-Middle)"]
        direction TB
        USB_A("Port USB-A")
        RELAY["Skrypt relay.py"]
        HIDG["/dev/hidg0"]
        USB_C("Port USB-C OTG")
        
        USB_A --> RELAY
        RELAY -- "Raport HID" --> HIDG
        HIDG --> USB_C
    end

    subgraph PC ["Stacja Robocza (Cel)"]
        direction TB
        PC_USB("Port USB PC")
        OS["System OS"]
        APP["Model Biometryczny"]
        
        PC_USB --> OS
        OS --> APP
    end

    KB -- "Kabel / 2.4GHz" --> USB_A
    USB_C -- "Zasilanie + USB HID" --> PC_USB
```

## Spis Treści
1. [Przygotowanie urządzenia pośredniczącego (Hardware-in-the-Middle)](#przygotowanie-urządzenia-pośredniczącego-hardware-in-the-middle)
   - [Konfiguracja interfejsu USB-C w trybie peryferyjnym (OTG)](#konfiguracja-interfejsu-usb-c-w-trybie-peryferyjnym-otg)
   - [Emulacja klawiatury HID za pomocą ConfigFS](#emulacja-klawiatury-hid-za-pomocą-configfs)
   - [Oprogramowanie przekaźnika klawiatury](#oprogramowanie-przekaźnika-klawiatury)
2. [Budowa modelu biometrycznej weryfikacji użytkownika](#budowa-modelu-biometrycznej-weryfikacji-użytkownika)
   - [Pozyskanie i wstępne przetwarzanie danych](#pozyskanie-i-wstępne-przetwarzanie-danych)
   - [Budowa tensorów i standaryzacja](#budowa-tensorów-i-standaryzacja)
   - [Podział walidacyjny i przygotowanie strumieni danych](#podział-walidacyjny-i-przygotowanie-strumieni-danych)
   - [Architektura ekstraktora cech (Encodera)](#architektura-ekstraktora-cech-encodera)
   - [Uczenie metryczne i kompilacja modelu](#uczenie-metryczne-i-kompilacja-modelu)
   - [Ewaluacja w zbiorze otwartym (Open-Set Evaluation) i metryki biometryczne](#ewaluacja-w-zbiorze-otwartym-open-set-evaluation-i-metryki-biometryczne)
   - [Zautomatyzowany dobór hiperparametrów](#zautomatyzowany-dobór-hiperparametrów)
   - [Wyniki optymalizacji hiperparametrów](#wyniki-optymalizacji-hiperparametrów)

## Przygotowanie urządzenia pośredniczącego (Hardware-in-the-Middle)
Stanowisko badawcze zrealizowano przy użyciu minikomputera Raspberry Pi 4 Model B pracującego pod kontrolą systemu [Raspberry Pi OS Lite (64-bit)](https://www.raspberrypi.com/documentation/computers/os.html). Urządzenie zostało skonfigurowane jako sprzętowy pośrednik pomiędzy fizyczną klawiaturą a badaną stacją roboczą (komputerem PC). W architekturze tej Raspberry Pi pełni rolę urządzenia typu USB Gadget / USB OTG, emulując sprzętową klawiaturę HID.

### Konfiguracja interfejsu USB-C w trybie peryferyjnym (OTG)
Domyślnie port USB-C w Raspberry Pi 4B służy wyłącznie jako wejście zasilania. Krokiem pozwalającym Raspberry Pi działać jako klawiatura jest aktywacja wbudowanego kontrolera OTG. Wprowadzono modyfikacje w plikach konfiguracyjnych systemu:

1. `/boot/firmware/config.txt` dodano wpis:
```
dtoverlay=dwc2,dr_mode=peripheral
```

>Wpis ten ładuje nakładkę drzewa urządzeń (Device Tree Overlay) dla kontrolera Synopsys DesignWare Core 2.0 (`dwc2`) oraz wymusza pracę portu USB-C w trybie urządzenia peryferyjnego (**peripheral**) wykorzystano przy tym [Using OTG mode on Raspberry Pi SBCs](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009276-WP-1-Using%20OTG%20mode%20on%20Raspberry%20Pi%20SBCs.pdf?utm_source=kapa#page=7).

2. `/boot/firmware/cmdline.txt` dodano polecenie ładowania wymaganych modułów jądra podczas startu systemu:
```
modules-load=dwc2,libcomposite
```
>Moduł `dwc2` służy do obsługi wyjścia kontrolera, a `libcomposite` umożliwia dynamiczne tworzenie wielofunkcyjnych urządzeń USB za pośrednictwem wirtualnego systemu plików ConfigFS

Po restarcie urządzenia następuje utworzenie katalogu `/sys/kernel/config/usb_gadget/`.

### Emulacja klawiatury HID za pomocą ConfigFS

Kolejnym krokiem było utworzenie skryptu konfigurującego port USB jako klawiaturę używając ConfigFS w folderze `/usr/local/bin/`. Używając dokumentacji [Linux USB gadget ConfigFS](https://github.com/torvalds/linux/blob/master/Documentation/usb/gadget_configfs.rst), [Linux USB gadget HID](http://github.com/torvalds/linux/blob/master/Documentation/usb/gadget_hid.rst) i blogu [Using rpi zero as keyboard setup and device definition](https://www.rmedgar.com/blog/using-rpi-zero-as-keyboard-setup-and-device-definition/) utworzono skrypt `/usr/local/bin/usb_gadget.sh` który wykonuje następujące czynności przy uruchomieniu w celach konfiguracyjnych:
1. **Tworzenie struktury urządzenia**: Tworzy katalog `rpi-keyboard` w `/sys/kernel/config/usb_gadget/` (Następne zdarzenia odbywają się relatywnie do tego katalogu)

2. **Definicję deskryptorów urządzenia** Zgodnie z dokumentacją [Linux USB gadget ConfigFS](https://github.com/torvalds/linux/blob/master/Documentation/usb/gadget_configfs.rst)
    - Identyfikator producenta (`idVendor`): 0x1d6b (Linux Foundation)
    - Identyfikator produktu (`idProduct`): 0x0104 (Multifunction Composite Gadget)
    - Numer wersji urządzenia (`bcdDevice`): 0x0100 (wersja 1.0.0)
    - Zgodność ze specyfikacją USB (`bcdUSB`): 0x0200 (standard USB 2.0).

3. **Deskryptory ciągów znaków**. Tworzony jest katalog dla języka `strings/0x409` gdzie kod ten oznacza język angielski (en-US). Zdefiniowano numer seryjny, nazwę producenta (Raspberry Pi) oraz nazwę handlową emulowanego urządzenia (Pi USB Keyboard)

4. **Konfiguracja zasilania**. Tworzona jest główna konfiguracja urządzenia w języku angielskim (`configs/c.1/strings/0x409`).
    - Zadeklarowano maksymalny pobór prądu, które zgodnie ze standardem USB 2.0 ustawiono na maksymalną możliwą wartość 500 mA. Pole to stanowi deklarację logiczną dla systemu hosta. Stabilna praca jednostki RPi 4B przy większym obciążeniu wymaga zapewnienia odpowiedniej wydajności prądowej ze strony portu hosta (np. portu USB-C zgodnego z Power Delivery / 3A) lub zastosowania dedykowanego rozdzielacza zasilania OTG gdyż zgodnie z zaleceniami wymaga ona 3A do stabilnej pracy co może prowadzić do niestabilnej pracy. Ustawienie to jednak nie jest zawsze respektowane przez urządzenia a samo urządzenie nie pracuje na za pełnym obciążeniu

5. **Definicja funkcji HID**. Następnie następuje konfiguracja funkcji urządzenia jako Human Interface Device poprzez utworzenie `functions/hid.usb0`. 
    - Protokół `functions/hid.usb0/protocol` ustawiony na `1` oznacza klawiaturę, `subclass` ustawiony na `1` ustawia *Boot Interface Subclass* [Microsoft Word - HID1_11](https://www.usb.org/sites/default/files/hid1_11.pdf), co zapewnia kompatybilność urządzenia na poziomie BIOS/UEFI stacji bazowej.
    - Zdefiniowano stałą długość raportu report_length = 8 bajtów.
    - Wprowadzono binarny deskryptor raportu (`report_desc`) użyto w tym celu narzędzia [HID Descriptor Tool](https://usb.org/document-library/hid-descriptor-tool), gdzie wybrano przykładowy deskryptor zgodny ze specyfikacją USB HID 1.11 dla klawiatury w standardzie 6KRO (6-Key Rollover).

6. **Aktywacja urządzenia**. Połączenie logiczne utworzonej funkcji z konfiguracją główną oraz powiązanie z kontrolerem UDC (USB Device Controller) poprzez zapis nazwy kontrolera z `/sys/class/udc` do węzła UDC. W efekcie w systemie powstaje plik znakowy `/dev/hidg0`
7. Na końcu utworzono serwis `/etc/systemd/system/usb-gadget.service` uruchamiający skrypt `usb_gadget.sh`. Po uruchomieniu serwisu podłączony komputer rozpoznał Raspberry jako nową klawiaturę.

### Oprogramowanie przekaźnika klawiatury
Do przechwytywania fizycznych zdarzeń z podłączonej do Raspberry Pi klawiatury i przekazywania ich do emulowanego interfejsu /dev/hidg0 opracowano skrypt  `relay.py`

>Skrypt napisano w wersji `python 3.13.5`, dodatkową zależnością jest `python3-evdev` którą zainstalowano w systemie.

1. Skrypt deklaruje mapowanie klawiszy oraz osobno klawiszy modyfikujących, plik urządzenia z którego będzie pobierać dane (weryfikacja i dopasowanie umożliwia wybranie urządzenia z listy `ls -l /dev/input/by-id/`) oraz pliku HID
2. Następuje weryfikacja wybranego urządzenia i przechwycenie go za pomocą wywoływania metody dev.grab() (odpowiednik ioctl `EVIOCGRAB`).
3. Blokowane jest też zamknięcie aplikacji przez kombinację Ctrl + C oraz dodawane jest zwolnienie `EVIOCGRAB` przy zamknięciu procesu (`SIGTERM`)
4. Skrypt na bieżąco śledzi stan klawiszy modyfikujących (jako maskę bitową w pierwszym bajcie) oraz zbiór aktywnych kodów klawiszy (do 6 jednoczesnych wciśnięć). Całość pakowana jest za pomocą modułu struct do 8-bajtowej ramki binarnej (`struct.pack('8B', modifier_state, 0, *keys)` 1 bajt klawiszy modyfikujących + 1 bajt pusty + 6 bajtów wciśniętych klawiszy) i mapując przyciski z `evdev` na standard HID do deskryptora `/dev/hidg0`
5. Skrypt uruchamiany jest jako usługa systemowa pi-keyboard.service, posiadająca zależność od uprzedniego wystartowania interfejsu USB Gadget (Requires=usb-gadget.service).
    

## Konfiguracja ścieżek

Ustawienia ścieżek w `settings` można nadpisać zmiennymi środowiskowymi o prefiksie `KDB_`. Bez nich obowiązują dotychczasowe lokalizacje w repozytorium. Zmienne są dziedziczone przez lokalne podprocesy; ścieżka do kodu importowanego w Pythonie jest wyznaczana niezależnie od katalogu roboczego i zachowuje istniejące `PYTHONPATH`.

Ścieżki względne są rozwiązywane względem `KDB_PROJECT_ROOT`, a sam względny `KDB_PROJECT_ROOT` względem katalogu kodu. Pusta wartość jest błędem. Nadpisanie katalogu zmienia domyślne ścieżki znajdujących się w nim plików; jawne nadpisanie pliku ma pierwszeństwo.

| Zmienna | Znaczenie |
|---|---|
| `KDB_PROJECT_ROOT` | Katalog bazowy ścieżek projektu; domyślnie katalog repozytorium. |
| `KDB_VERIFICATION_DIR`, `KDB_ATTACK_DIR` | Katalogi kodu etapów weryfikacji i ataku. |
| `KDB_KEYSTROKE_DATA_DIR`, `KDB_EMBEDDING_DATA_DIR` | Katalog danych surowych oraz danych modelu. |
| `KDB_TRAIN_DATA_PATH`, `KDB_VALIDATION_DATA_PATH`, `KDB_EVALUATION_DATA_PATH` | Pliki zbiorów treningowego, walidacyjnego i testowego. |
| `KDB_META_PATH` | Metadane aktualnego zbioru. Metadane konkretnego modelu znajdują się obok jego wag. |
| `KDB_ATTACK_RESULTS_DIR`, `KDB_CENTROID_PATH` | Wyniki ataku i domyślny centroid. |
| `KDB_ATTACK_SETUP_DIR`, `KDB_ATTACK_HARDWARE_DIR`, `KDB_ATTACK_PI_SITE_DIR` | Katalogi skryptów ataku. |
| `KDB_VERIFIER_SCRIPT`, `KDB_CENTROID_SCRIPT`, `KDB_PROFILE_SCRIPT`, `KDB_EVALUATE_ONLINE_SCRIPT` | Jawne ścieżki do skryptów uruchamianych przez orkiestrator. |
| `KDB_OVERRIDE_FILE`, `KDB_REGISTRY_FILE`, `KDB_MASTER_RESULTS_CSV` | Plik override, rejestr i wyniki sweepu. |
| `KDB_ANALYSIS_RESULTS_DIR` | Katalog wykresów analizy modeli. |
| `KDB_HID_PATH` | Plik urządzenia HID na Raspberry Pi; domyślnie `/dev/hidg0`. |

Przykład na Windows, przed uruchomieniem programu:

```powershell
$env:KDB_EMBEDDING_DATA_DIR = 'D:\eksperyment\dane'
$env:KDB_ATTACK_RESULTS_DIR = 'D:\eksperyment\wyniki'
```

Katalogi nadrzędne jawnie wskazanych plików muszą istnieć. Zbiory treningowy, walidacyjny i testowy muszą mieć różne ścieżki i nazwy plików, ponieważ nazwy są kluczami sum kontrolnych w metadanych. Zmienne hosta nie są automatycznie przesyłane przez SSH: ustawienia urządzenia Raspberry Pi należy skonfigurować osobno w jego środowisku. Błędny JSON lub niedozwolone klucze w pliku override zatrzymują program zamiast po cichu stosować inne ustawienia. Sweep nie nadpisuje już istniejącego pliku override.

## Budowa modelu biometrycznej weryfikacji użytkownika
Kluczowym elementem od którego rozpoczęto pracę jest stworzenie systemu rozpoznawania tożsamości użytkownika na podstawie dynamiki pisania na klawiaturze (ang. *Keystroke Dynamics*). Wstępne system oparto na architekturze rekurencyjnej sieci neuronowej LSTM działającej jako klasyfikator w zbiorze zamkniętym (ang. *Closed-Set Identification*). Model ten pozwolił na weryfikację struktury danych, jednak ze względu na ograniczoną liczbę próbek przypadających na jednego użytkownika osiągał niską dokładność na poziomie ok. 41%. 

W związku z tym zdecydowano o zmianie na weryfikację Open-Set z wykorzystaniem uczenia metrycznego oraz warstwy Embeddings. Zamiast klasyfikować konkretnych, znanych z góry użytkowników, sieć uczy się przekształcać styl pisania w 128-wymiarowy wektor cech biometrycznych. Zmiana architektury pozwoliła na podniesienie skuteczności identyfikacji Top-1 do poziomu **93-95%** przy EER (Equal Error Rate) wynoszącym ok. 2%. Podejście to pozwoliło także na bezproblemowe rejestrowanie nowych użytkowników bez konieczności ponownego trenowania sieci neuronowej.

### Pozyskanie i wstępne przetwarzanie danych
Do treningu oraz ewaluacji modelu wykorzystano publiczny zbiór danych **Aalto University 136M Keystrokes Dataset** (*Large-Scale Human Typing Dataset*), udostępniony m.in. na platformie Kaggle [Large-Scale Human Typing Dataset](https://www.kaggle.com/datasets/mdnaimislam165436/large-scale-human-typing-dataset-136m-keystrokes). Bazę pobrano, a jej pliki przeniesiono do katalogu ze skryptem pod nazwą `2_verification_model/raw_data`.


Skrypt `1_prepare_embedding_data.py` posiada zmienne konfiguracyjne ustawiające:
- Katalogi wejściowe (`DATA_DIR`) w którym znajdują się pliki z bazy danych oraz wyjściowe (`EMBEDDING_DATA_DIR`) do którego zostaną zapisane pliki osadzeń
- Liczbę użytkowników w zbiorze treningowym (`TRAIN_USERS`), walidacyjnym (`VAL_USERS`) oraz testowym hold-out (`TEST_USERS`)
- Ziarno używane do generacji zdarzeń pseudolosowych (`RANDOM_SEED`) zapewniające powtarzalność eksperymentów
- Maksymalna długość sekwencji w pojedynczej próbce (`MAX_LEN = 80`)
- Minimalna liczbę uderzeń klawiszy wymaganą do uznania zdania za kompletną próbkę (`MIN_SECTION_KEYSTROKES = 10`)
- Minimalna liczbę poprawnych zdań wymaganą do zakwalifikowania użytkownika (`MIN_SECTIONS = 10`)

Proces ekstrakcji rozpoczyna się od pobrania listy wszystkich plików znajdujących się we wskazanym katalogu z danymi i losowego przetasowania ich kolejności. Następnie skrypt selekcjonuje  grupy użytkowników: najpierw zbiory walidacyjny (`VAL_USERS`) i testowy (`TEST_USERS`), a z pozostałej puli zbiór treningowy (`TRAIN_USERS`). Dla każdego kandydata wykonywana jest następująca procedura:

- Wpisy posiadające niepoprawne dane są odrzucane.
- Dla każdego pliku odczytuje się próbki danego użytkownika jeżeli jest ich wystarczająco użytkownik zostaje dodany do grupy
- W każdym pliku znajdują się teksty które użytkownik miał wpisać oraz dokładne czasy wciśnięcia danych klawiszy. Dane grupowane są według identyfikatora wpisywanego zdania (`TEST_SECTION_ID`). Sekcje krótsze niż `MIN_SECTION_KEYSTROKES` są pomijane, a dłuższe  skracane do `MAX_LEN` znaków.
- Dla każdego wciśnięcia klawisza wyznaczane są trzy cechy czasowe:
    - Czas przytrzymania klawisza (Hold Time) ograniczony w zakresie [0, 1000] ms
    - Flight time czyli czas od puszczenia poprzedniego klawisza do wciśnięcia bieżącego w zakresie [-500, 2000] ms gdzie ujemny czas oznacza że użytkownik nie zdążył puścić poprzedniego klawisza przed wciśnięciem aktualnego (roll-over). Dla pierwszego znaku w zdaniu przyjmuje się wartość 0. Przed dalszym przetwarzaniem do wartości dodawany jest offset 500 przesuwający zakres do [0, 2500] ms. 
    - Press-to-press czas pomiędzy kolejnymi wciśnięciami klawiszy, ograniczony do przedziału [0, 2000]
- Ze względu na silną prawostronną skośność rozkładu czasów reakcji, na powyższych trzech cechach wykonywana jest transformacja logarytmiczna $x' = \ln(1 + x)$.
- kod klawisza ograniczany [0, 255] do którego dodawany jest offset 1 w celu przesunięcia zakresu do [1, 256] i odróżnienia sztucznie wypełnionych klawiszy w  sekwencji w późniejszym kroku.

### Budowa tensorów i standaryzacja

Po wybraniu użytkowników grupy treningowej oraz ewaluacyjnej sekcje o zmiennej długości są dopełniane zerami do stałego wymiaru `MAX_LEN` i pakowane w trzy struktury tablicowe:
- timing - trójwymiarowy tensor cech czasowych zawierający czasy przytrzymania, flight i press-to-press `[N_sections, MAX_LEN, 3]`
- keys - dwuwymiarowa macierz kodów klawiszy o wymiarach `[N_sections, MAX_LEN]`
- user_id - jednowymiarowy wektor identyfikatorów użytkowników `[N_sections]`

Następnie wyłącznie na zbiorze treningowym z pominięciem pozycji zawierających padding (`keys > 0`) - obliczana jest wartość średnia ($\mu$) oraz odchylenie standardowe ($\sigma$) dla każdej z trzech cech czasowych. Na ich podstawie przeprowadzana jest standaryzacja Z-score zarówno dla zbioru treningowego, jak i ewaluacyjnego (zapobiega to zjawisku wycieku danych, ang. *data leakage*).

$$z = \frac{x' - \mu}{\sigma}$$

Gotowe tensory zapisywane są w trzech rozłącznych archiwach (3-way split):
- `train.npz` - zbiór uczący wykorzystywany do optymalizacji wag ekstraktora cech z klasyfikatorem kątowym,
- `eval_val.npz` - zbiór walidacyjny tożsamości nienależących do zbioru treningowego, dedykowany do doboru hiperparametrów w procedurze przeszukiwania siatki (Grid Search / Sweep),
- `eval_test.npz` - odizolowany zbiór testowy typu hold-out, służący wyłącznie do ostatecznej ewaluacji najlepszego modelu oraz testów podatności HIL (co eliminuje błąd test-set selection bias).

Dodatkowo generowany jest plik `meta.joblib`, opisujący aktualnie przygotowane archiwa: zawiera `mean`, `std`, identyfikatory uczestników i sumy SHA-256 archiwów. Jest to metadana zbiorów, a nie uniwersalny scaler wszystkich modeli.

### Podział walidacyjny i przygotowanie strumieni danych

Skrypt `2_train_embedding.py` odpowiada za proces uczenia głębokiego. Po wczytaniu danych uzyskanych w poprzednich krokach skrypt odczytuje liczbę klas w zbiorze treningowym, długość pojedynczej sekwencji, liczbę cech czasowych.

Zbiór treningowy dzielony jest w sposób stratyfikowany na dwa podzbiory: dla każdego użytkownika losowane są 2 sekcje trafiające do zbioru walidacyjnego (`validation_dataset`), natomiast pozostałe sekcje tworzą właściwy zbiór uczący (`train_dataset`). Dane opakowywane są w potoki `tf.data.Dataset` z podziałem na wsady (`BATCH_SIZE = 256`).

### Architektura ekstraktora cech (Encodera)

Ekstraktor cech został zaprojektowany jako jednowymiarowa sieć splotowa (**1D CNN**), przekształcająca sekwencję uderzeń w 128-wymiarowy wektor osadzenia.Wykonywane są do tego następujące czynności:
- Ustawienie 2 wejść: sieć przyjmuje równolegle tensor czasów `timing` o kształcie `(80, 3)` oraz wektor klawiszy `keys` o kształcie `(80,)`.
- Warstwa osadzeń zmienia kod klawisza na wektor na 16-wymiarowe gęste wektory cech (`KEY_EMBEDDING_DIM = 16`). Pozwala to uniknąć sztucznego wartościowania numerycznego kodów ASCII/Keycode. Wyjście warstwy łączone jest (`Concatenate`) z cechami czasowymi wzdłuż ostatniej osi, tworząc reprezentację o wymiarze 19 cech na każdy krok czasowy.
- Następnie tworzony jest hierarchiczny stos splotowy (`Conv1D` + `LayerNormalization`) dane przechodzą przez trzy kolejne bloki splotowe z funkcją aktywacji ReLU oraz dopełnieniem `padding='same'`:
    1. Pierwsza warstwa (64 filtry, rozmiar jądra $K=3$) analizuje lokalne sąsiedztwo 3 uderzeń, ekstrahując cechy na poziomie digramów i trygramów.
    2. Druga warstwa (128 filtrów, rozmiar jądra $K=3$) operując na wyjściu warstwy pierwszej, rozszerza efektywne pole recepcyjne (ang. *Receptive Field*) do 5 uderzeń ($3 + 3 - 1 = 5$), co pozwala na analizę rytmiki na poziomie krótkich słów i sylab.
    3. Trzecia warstwa (128 filtrów, rozmiar jądra $K=5$) rozszerza pole recepcyjne do 9 kolejnych wciśnięć ($5 + 5 - 1 = 9$), wychwytując globalne tempo pisania całych wyrazów i fraz.
    
    > Po każdej warstwie splotowej zastosowano **normalizację warstwową (`LayerNormalization`)**. Wybrano ją zamiast normalizacji wsadowej (`BatchNormalization`), ponieważ oblicza ona statystyki niezależnie dla każdej próbki, co gwarantuje identyczne działanie modelu podczas późniejszego wnioskowania na pojedynczych zdaniach w czasie rzeczywistym.
- Dodawana jest maskowana agregacja. Na podstawie wektora `keys` nakłada maskę binarną odrzucającą pozycje paddingu (`keys == 0`), a następnie wylicza wartość średnią (`mean`) oraz maksymalną (`max`) z rzeczywistych uderzeń dla każdego ze 128 filtrów. Złączenie obu statystyk daje wektor 256-wymiarowy.
- Regularyzacja i projekcja. Po zastosowaniu warstwy `Dropout(0.3)` warstwa gęsta (`Dense`) rzutuje 256 cech na docelowy 128-wymiarowy wektor wyjściowy (`typing_embedding`).

### Uczenie metryczne i kompilacja modelu

W celu wytrenowania encodera, na jego wyjściu dołączana jest tymczasowa głowica klasyfikacyjna `CosineClassifier` oraz funkcja straty z marginesem kątowym (wzorowana na architekturze **CosFace / Large Margin Cosine Loss**):
- Wewnątrz warstwy `CosineClassifier` zarówno 128-wymiarowy wektor z encodera, jak i macierz wag reprezentujących klasy użytkowników są normalizowane w normie $L_2$ do długości jednostkowej. Ich iloczyn skalarny wyznacza kosinus kąta ($\cos\theta$) pomiędzy próbką a wzorcem danej klasy, który następnie mnożony jest przez współczynnik skali (`COSINE_SCALE`).
- Funkcja straty: etykiety użytkowników kodowane są w formacie *one-hot*. Od wartości podobieństwa kosinusowego dla prawdziwej klasy odejmowany jest stały margines bezpieczeństwa (`COSINE_MARGIN`), a wynik podawany jest do funkcji entropii krzyżowej (*Categorical Crossentropy*). Wymusza to na sieci minimalizację wariancji wewnątrzklasowej (próbki tej samej osoby muszą leżeć znacznie bliżej siebie niż wynikałoby to ze zwykłej granicy decyzyjnej).

$$L_{\text{LMCL}} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{e^{s (\cos(\theta_{y_i, i}) - m)}}{e^{s (\cos(\theta_{y_i, i}) - m)} + \sum_{j \neq y_i} e^{s \cos(\theta_{j, i})}}$$

Mechanizm ten wymusza jednoczesną maksymalizację separacji międzyklasowej oraz minimalizację wariancji wewnątrzklasowej.

Model kompilowany jest z optymalizatorem **Adam** (współczynnik uczenia $10^{-3}$) i trenowany przez maksymalnie `EPOCHS = 40` epok pod kontrolą dwóch mechanizmów:
- `ReduceLROnPlateau`: redukuje współczynnik uczenia o połowę (`factor=0.5`), jeśli przez 2 epoki błąd walidacyjny (`val_loss`) nie ulegnie poprawie, co umożliwia precyzyjne osiągnięcie minimum lokalnego.
- `EarlyStopping`: przerywa proces uczenia, gdy przez 4 kolejne epoki strata walidacyjna przestaje maleć, przywracając automatycznie zestaw wag z najlepszej epoki (`restore_best_weights=True`).

Po zakończeniu treningu warstwa `CosineClassifier` (wraz z wagami przypisanymi do użytkowników treningowych) jest odrzucana. Wyizolowany ekstraktor cech jest zapisywany do pliku wskazanego przez `--output`, gotowy do ewaluacji w zbiorze otwartym oraz integracji z systemem detekcji i spoofingu.

### Ewaluacja w zbiorze otwartym (Open-Set Evaluation) i metryki biometryczne

Ewaluacja modelu realizowana jest przez funkcje `evaluate_open_set` i `evaluate_dataset` na zbiorze osób, które nie brały udziału w fazie uczenia. W zależności od etapu badań procedura korzysta z dwóch niezależnych zbiorów:
- `eval_val.npz`: podczas automatycznego przeszukiwania przestrzeni hiperparametrów (run_model_sweep.py),
- `eval_test.npz`: podczas końcowej ewaluacji wybranego modelu z estymacją przedziałów ufności metodą bootstrap.

Domyślnie `EVAL_USERS=400`: 200 różnych osób trafia do walidacji, a pozostałe 200 do testu hold-out. Przygotowanie danych wymaga pełnej liczby kwalifikujących się osób. Dla galerii 200 osób losowy poziom Top-1 wynosi 1/200 (0,5%).

Proces ewaluacji składa się z dwóch etapów: rejestracji profilu (enrollment) oraz prób weryfikacyjnych (probes).

#### Procedura ewaluacyjna
Dla każdego użytkownika testowego zbiór jego sekcji dzielony jest losowo na część referencyjną oraz testową:
1. **Generowanie wektorów osadzeń (Embedding Extraction):** Wszystkie sekcje ze zbioru testowego przekazywane są do encodera, a uzyskane 128-wymiarowe wektory poddawane są normalizacji $L_2$ do długości jednostkowej.
2. **Rejestracja profilu (Enrollment):** W oparciu o parametr `ENROLL_SIZES = (1, 3, 5, 8)` skrypt symuluje różne warianty wdrożeniowe.
3. **Próby weryfikacyjne (Probes):** Pozostałe sekcje użytkownika stanowią próbki testowe.
4. **Obliczanie podobieństwa:** Dla każdej próbki testowej obliczany jest iloczyn skalarny z centroidami wszystkich zarejestrowanych tożsamości, co ze względu na normalizację wektorów odpowiada czystemu podobieństwu kosinusowemu (ang. *Cosine Similarity*).
5. **Uśrednianie wyników:** Aby wyeliminować wpływ losowego doboru zdań referencyjnych, cała procedura powtarzana jest wielokrotnie (`EVAL_REPEATS = 20`), a ostateczne wyniki podawane są wraz z odchyleniem standardowym.

#### Zastosowane metryki jakości
Dobór metryk ewaluacyjnych podporządkowano założeniom adaptacyjnego uwierzytelniania kontekstowego (Risk-Based Authentication - RBA). W wielopoziomowej polityce kontroli dostępu: przynależność wzorca do Top-5 nie wymaga dodatkowych akcji, wynik w przedziale Top-6-Top-10 wymusza weryfikację dwuskładnikową (2FA), natomiast odrzucenie z czołowej dziesiątki traktowane jest jako anomalia i skutkuje przerwaniem sesji.

* **Top-1, Top-5, Top-10 Accuracy:**
  Odsetek prób, w których właściwa tożsamość znalazła się odpowiednio na pierwszej, w pierwszych 5 lub 10 pozycjach najbardziej zbliżonych szablonów.
* **Equal Error Rate (EER):**
  Wyznacza punkt na krzywej ROC, w którym różnica FAR (False Acceptance Rate) i FRR (False Rejection Rate) jest najmnejsza.
* $\text{FRR}_{\text{FAR}=1\%}$ oraz $\text{FRR}_{\text{FAR}=0.1\%}$
  Prawdopodobieństwo fałszywego odrzucenia autentycznego użytkownika przy zachowaniu rygorystycznych progów akceptacji obcych.
* **AUC (Area Under Curve):** 
  Całkowite pole pod krzywą ROC, ilustrujące ogólną sprawność modelu na różnych poziomach progów decyzyjnych.

### Zautomatyzowany dobór hiperparametrów
Aby wybrać odpowiednie parametry modeli do późniejszych testów zaimplementowano mechanikę zautomatyzowanej podmiany parametrów oraz skrypt `run_model_sweep.py`. Jego zadaniem jest bezobsługowe generowanie modeli za pomocą uruchamiania `2_verification_model/1_prepare_embedding_data.py` oraz `2_verification_model/2_train_embedding.py` ze zmodyfikowanymi ustawieniami (`settings`) za pomocą plików `sweep_override.json`. Skrypt ma zaimplementowany mechanizm wznowienia testów poprzez plik `sweep_registry.json` dzięki temu można wznowić przerwane generowanie od ostatnio zbudowanej konfiguracji.

#### Architektura skryptu run_model_sweep.py

Mechanizm przeszukiwania siatki (Grid Search) oparty na tym skrypcie realizuje następujące zadania:

- **Przeszukiwanie przestrzeni hiperparametrów**:
    - `MAX_SECTION_LEN` (wartości: 60, 80, 100): maksymalna długość pojedynczej analizowanej sekwencji znaków.
    - `EMBEDDING_DIM` (wartości: 64, 128, 256): pojemność informacyjna wektora osadzeń.
    - `EPOCHS` (wartości: 30, 40): maksymalna liczba epok w uczeniu
    - `TRAIN_USERS` (wartości: 5_000, 15_000, 30_000): liczebność puli tożsamości dostępnych podczas fazy trenowania.
    - Parametry warstwy klasyfikacyjnej: `COSINE_SCALE` (15.0, 30.0) oraz `COSINE_MARGIN` (0.1, 0.2), regulujące rygor grupowania wektorów wokół centroidów klas.

Sweep obejmuje 216 konfiguracji. `EVAL_USERS=400` jest częścią konfiguracji i identyfikatora, dzięki czemu nowe wyniki nie są utożsamiane ze starszymi przebiegami. Jeżeli istniejący plik wyników ma niezgodny nagłówek, należy wskazać osobny plik przez `KDB_MASTER_RESULTS_CSV`. Sweep korzysta z domyślnych plików roboczych w `embedding_data`; aby zachować istniejące dane, przed uruchomieniem należy wskazać osobny katalog przez `KDB_EMBEDDING_DATA_DIR`.

- **Izolacja pamięci**: Aby zapobiec fragmentacji i wyciekom pamięci GPU/RAM podczas treningu zastosowano wzorzec process spawning. Skrypt `run_model_sweep.py` za pomocą biblioteki subprocess wywołuje procesy uczące. Po zakończeniu zadania przez każdy podproces pamięć jest systemowo i całkowicie zwalniana.

- **Zapis konfiguracji modelu**: Skrypt przydziela każdemu trenowanemu wariantowi unikalny identyfikator skrótu na podstawie konfiguracji `config_id`. Model zapisywany jest do `encoder_<config_id>.keras`. Tworzony jest też plik opisujący parametry `config_<config_id>.json` zawierający między innymi `MAX_SECTION_LEN` i `EMBEDDING_DIM`.
- **Scaler przypisany do modelu**: Dla każdego nowo wytrenowanego wariantu zapisywany jest `meta_<config_id>.joblib`, zawierający scaler treningowy, informacje o uczestnikach, długość sekwencji oraz SHA-256 wag. Trening poza sweepem zapisuje metadane obok pliku wskazanego przez `--output`, np. `meta_typing_encoder.joblib` obok `typing_encoder.keras`. Te pliki należy przechowywać razem z wagami.

Starsze encodery bez własnych metadanych nie mogą być automatycznie powiązane z obecnym `meta.joblib`: należy przywrócić oryginalny artefakt z treningu w nowym formacie (w tym sumę wag i długość sekwencji) albo wytrenować wariant ponownie. Wznowienie starego sweepu nie odtwarza brakujących metadanych zakończonych konfiguracji. Starsze archiwa danych bez sum kontrolnych w `meta.joblib` wymagają ponownego przygotowania.

Do przygotowania ataku należy wskazać wybrany model przez `prepare_attack.py --model <ścieżka> --output <manifest>`. Manifest wiąże go z metadanymi modelu i aktualnym zbiorem testowym. Skrypty HIL sprawdzają sumy kontrolne; dane testowe są przeliczane ze scalera aktualnego zbioru na scaler modelu, z zachowaniem zerowego paddingu. Zbiór musi mieć okno co najmniej tak długie jak model, a jego użytkownicy nie mogą należeć do zbioru treningowego ani walidacyjnego modelu.

Nie ma globalnej ścieżki domyślnego modelu ani manifestu (`KDB_ENCODER_PATH` i `KDB_ATTACK_CONFIG_PATH` nie są już używane). Samodzielny trening wymaga `2_train_embedding.py --output <model.keras>`; ewaluacja istniejącego modelu używa `2_train_embedding.py --encoder <model.keras> --split test`. Sweep sam przekazuje ścieżkę wyjściową do podprocesu.

Generator profilu i centroidu wymaga `--model <model.keras>`. Serwer oraz ewaluacja offline i online wymagają zarówno `--model <model.keras>`, jak i `--config <manifest.json>`; ewaluacja online wymaga również śladów i centroidu. Orkiestrator wymaga `--config <manifest.json>` i pobiera model z manifestu, po sprawdzeniu jego sumy kontrolnej. `prepare_attack.py` nie nadpisuje istniejącego manifestu.

Po wczytaniu archiwum `timing` i `keys` są przycinane do długości stałych wejść modelu. Długości wejść `timing` i `keys` oraz zapisane metadane muszą być zgodne; zbyt krótkie dane lub niezgodność powodują błąd przed inferencją.
- **Zapis danych**: Na podstawie identyfikatora `config_id` generowany jest plik `curves_<config_id>.json` zawierający punkty krzywych ROC, DET i CMC do celu analizy wyników

> Należy przygotować się na długie obliczenia. Testy przeprowadzono na osobistej maszynie co zajeło około ? dni pracy. (Przy okazji spaliłem 1 procesor)

### Wyniki optymalizacji hiperparametrów

|*Nazwa modelu*|TBA|
|---|---|
|Model|Testy trwają|

## Budowa systemu ataku na model weryfikacyjny
Celem tego etapu prac było zaprojektowanie sprzętowego systemu potrafiącego przeprowadzić udany atak typu *spoofing* na system z zaimplementowanym modelem biometrycznym. Wybrano architekturę Hardware-in-the-Loop (HIL) symulując sytuację w której atakujący ma fizyczny dostęp do komputera a ostatnim elementem zabezpieczeń przed wykonaniem złośliwych komend jest model biometryczny. Atak realizowany jest za pośrednictwem urządzenia Raspberry Pi, pracującego w trybie USB Gadget, co symuluje działanie rzeczywistego, złośliwego urządzenia peryferyjnego (np. zainfekowanej klawiatury).

### Metodologia testów podatności i dobór modeli
W celu przeprowadzenia ewaluacji skuteczności ataku sprzętowego wytypowano cztery specyficzne warianty modeli o skrajnych parametrach architektonicznych. Takie podejście pozwoliło na weryfikację hipotez dotyczących wpływu zjawisk fizycznych (takich jak narzut czasowy stosu USB i sprzętowy *jitter*) na zjawisko demaskowania ataków.

Wyselekcjonowano następujące warianty modeli testowych:
1. **Model referencyjny (`MAX_SECTION_LEN = 100`, `EMBEDDING_DIM = 64`)**
   Wariant sieci (`1bdc3bf8de73`), który podczas ewaluacji w zbiorze otwartym osiągnął najniższy wskaźnik Equal Error Rate (EER) i najwyższą stabilność generalizacji. Stanowi on główny punkt odniesienia. Z uwagi na maksymalne okno decyzyjne, sprawdzi on od razu zjawisko kumulacji opóźnień (hardware jitter). Hipoteza zakłada, że przy tak długiej sekwencji naturalne narzuty czasowe mikroprocesora Raspberry Pi ulegną nałożeniu, demaskując mechaniczny charakter ataku.

2. **Model krótkiego okna i dużej pojemności (`MAX_SECTION_LEN = 60`, `EMBEDDING_DIM = 256`)**
   Wariant (`62e0c8041e5a`) stanowiący skrajne architektoniczne przeciwieństwo modelu referencyjnego (zajął 2. miejsce w rankingu offline). Z perspektywy wektora ataku jest to wariant teoretycznie najbardziej podatny na sprzętowy spoofing. Krótka transmisja drastycznie zmniejsza prawdopodobieństwo zgubienia pakietów przez interfejs `/dev/hidg0`, a ogromna pojemność wektora (256 cech) bada podatność na naśladowanie wyuczonych anomalii rytmicznych w słabiej skompresowanej przestrzeni.

3. **Model architektury zrównoważonej (`MAX_SECTION_LEN = 80`, `EMBEDDING_DIM = 128`)**
   Wariant ("złoty środek", `152c765690ed`), który bada najczęstszy kompromis inżynieryjny. Charakteryzuje się rozmiarem okna zbliżonym do mediany rzeczywistego rozkładu długości zdań oraz umiarkowaną kompresją przestrzeni metrycznej. Wprowadza on punkt odniesienia dla standardowych wdrożeń przemysłowych.

4. **Model izolujący zmienną transmisji sprzętowej (`MAX_SECTION_LEN = 60`, `EMBEDDING_DIM = 64`)**
   Wariant (np. `ff25632779c2`) zachowujący tę samą, silną kompresję przestrzenną (64D) co model referencyjny, lecz ograniczony do najkrótszego okna (60 zdarzeń). Zestawienie jego wyników fizycznych z wynikami wariantu pierwszego pozwoli na analityczne wyizolowanie wpływu samego czasu przebywania na magistrali USB na ostateczną detekcję anomalii.

### Ekstrakcja danych i przygotowanie ataku

Aby przygotować atak należy być w posiadaniu odpowiednich danych zawierających czasy wciśnięcia klawiszy. W naszym scenariuszu atakujący podstawił wcześniej złośliwą stronę lub inny keyloger w celu pozyskania tych danych. W przypadku tej pracy wyodrębniono z bazy testowej zestaw danych uwierzytelniających oraz ustalono warunki sukcesu ataku (progu decyzyjnego RBA). Proces ten realizowany jest na środowisku hosta w trzech zautomatyzowanych krokach.

#### 1. Konfiguracja ataku i kalibracja progu decyzyjnego (`prepare_attack.py`)
O ile w tle system ochrony może bazować na miękkiej ocenie rankingowej (Risk-Based Authentication z progami Top-5/Top-10), o tyle sam sprzętowy atak spoofingowy symuluje proces bezpośredniego logowania lub autoryzacji (weryfikacja 1:1). W tym trybie system nie tworzy rankingu, lecz sprawdza, czy bezwzględne podobieństwo kosinusowe wygenerowanej próbki do zadeklarowanego profilu ofiary przekracza ścisły próg bezpieczeństwa.

Ustawienie tego progu na sztywno zakłamałoby wyniki testów fizycznych. W tym celu opracowano skrypt prepare_attack.py, który pełni rolę głównego inicjatora eksperymentu, realizując trzy kluczowe zadania:
- **Dynamiczna parametryzacja:**
Algorytm odczytuje architekturę badanego wariantu sieci neuronowej `MAX_SECTION_LEN` oraz pojemność wektora `EMBEDDING_DIM`.
- **Dynamiczny podział w pamięci (In-Memory Split):**
Aby zapobiec zjawisku wycieku danych (data leakage), skrypt wczytuje zbiór ewaluacyjny i dynamicznie dzieli go na dwie hermetyczne grupy. Tożsamości użyte do kalibracji progu nigdy nie pokrywają się z pulą, z której losowane są docelowe ofiary ataku.
- **Kalibracja progu akceptacji (EER Threshold):**
Wyszukuje empirycznie wartość progu, przy którym różnica między wartościami False Acceptance Rate (FAR) oraz False Rejection Rate (FRR) jest zminimalizowana. Ponieważ zbiór danych autentycznych i intruza jest zbiorem skończonym i dyskretnym, algorytm wskazuje optymalne przybliżenie punktu przecięcia.

Wyliczone parametry, próg EER oraz wylosowane z bezpiecznej puli ofiary (`TARGET_USERS_COUNT`) zapisywane są w nadrzędnym pliku manifestu, który steruje całym późniejszym procesem.

#### 2. Generowanie wzorca biometrycznego ofiary (`generate_centroid_for_user.py`)
System uwierzytelniający musi posiadać system rejestracji w wyniku którego uzyska szablon, z którym będzie porównywać dane z USB. Skrypt `generate_centroid_for_user.py` symuluje etap rejestracji (enrollment) w docelowym systemie bezpieczeństwa. Pobiera określoną przez `ENROLLMENT_SIZE` liczbę próbek rejestracyjnych (pochodzących ze zbioru ewaluacyjnego) przypisanych do tożsamości ofiary, przepuszcza je przez sieć neuronową 1D-CNN wskazaną przez `--model` i uśrednia uzyskane wektory o `EMBEDDING_DIM` wymiarach do postaci pojedynczego centroidu. Centroid ten podlega **normalizacji L2** i jest zapisywany w postaci pliku binarnego `.npy`

#### 3. Wyodrębnienie modelu rytmiki do spoofingu sprzętowego (`generate_profile.py`)
Skrypt realizuje zadanie od strony napastnika. Jego celem jest sprofilowanie ofiary na podstawie podsłuchanych próbek jej pisania.Skrypt na Raspberry Pi operuje w przestrzeni czasu fizycznego dlatego wymaga surowych statystyk klawiaturowych. Skrypt:
- Agreguje czasy przytrzymania poszczególnych klawiszy (Hold Time) oraz czasy przejść między parami klawiszy (Flight Time)
- Odtwarza surowe czasy fizyczne, odwracając zastosowaną wcześniej w modelu transformację (Z-score oraz $\ln(1+x)$).
- Agreguje rozkłady prawdopodobieństwa zachowań ofiary z podziałem na poszczególne kody znaków (`holds_by_key`) i digramy (`flights_by_pair`), a także wylicza globalną średnią ($\mu$) i odchylenie standardowe ($\sigma$) rytmiki, co w etapie sprzętowym pozwoli wygenerować szum maskujący intruza.

Wyprowadzony zestaw cech czasowych napastnika zapisywany jest do struktury JSON, która fizycznie trafia na pamięć układu emulującego 

### Przeprowadzenie ataku

#### Serwer weryfikacji
Elementem atakowanym jest skrypt `start_verification_server.py` uruchomiony na komputerze do którego podłączyliśmy raspberry Pi. Pełni on rolę systemu autoryzacyjnego: nasłuchuje zdarzeń systemowych, przechwytuje pakiety wciśnięć z fizycznego interfejsu i przepuszcza je przez model sieci, dokonując weryfikacji 1:1.

Z uwagi na specyfikę ataku sprzętowego, architekturę serwera zaprojektowano z zachowaniem następujących mechanizmów ochronnych i standaryzacyjnych:

- **Asynchroniczne limity czasowe i warunki zakończenia:**
Po odebraniu `END_TEST` serwer czeka maksymalnie 30 sekund na przechwycenie pełnego okna i zwolnienie wszystkich zarejestrowanych klawiszy. Jeśli pełne okno zostało już przechwycone, oczekiwanie kończy się wcześniej. W trybie orkiestratora niezgodność liczby lub kolejności zdarzeń z oczekiwaną sekwencją powoduje odrzucenie próby; samodzielny serwer bez tej kontroli może ocenić krótszą próbkę z paddingiem.

- **Mapper kodów klawiszy**
Baza nauki modelu operowała na *Aalto* w której zapisane były identyfikatory klawiszy przeglądarki. Mapper pozwala zmienić standardowe kody klawiszy na odpowiedniki z JavaScript. Dodatkowo dodawany jest offset 1 zgodnie ze wcześniejszą konwencją pustych znaków.

- **Tolerancja na zgubione pakiety (Dropped Keystrokes):**
W warunkach ataku sprzętowego HIL naturalnym zjawiskiem jest gubienie pojedynczych raportów przez magistralę USB. Z tego powodu po zakończeniu nasłuchu system nie wymusza na buforze posiadania pełnej liczby uderzeń zgodnej z rozmiarem wejścia sieci (`MAX_SECTION_LEN`). Do przeprowadzenia inferencji wystarczy spełnienie logicznego minimum zdefiniowanego przez `MIN_SECTION_KEYSTROKES`. Brakujące zdarzenia w tensorze są bezpiecznie uzupełniane zerowym paddingiem, co pozwala modelowi ocenić skuteczność ataku wyłącznie na bazie fizycznie dostarczonych uderzeń.

- **Restrykcyjna izolacja metryk ewaluacyjnych**
Skrypt wywoływany jest niezależnie dla każdej pojedynczej próby ataku. Serwer przyjmuje na wejściu centroid tożsamości atakowanej (`--centroid`), a następnie oczekuje na wstrzyknięcie profilu napastnika. Wynik weryfikacji kosinusowej, obliczany na znormalizowanych wektorach, wraz ze zliczoną fizycznie liczbą wprowadzonych znaków, zapisywany jest w hermetycznym pliku JSON (`--result`).

### Orkiestrator ataku HIL i macierz prób
Orkiestratorem tego etapu testowanie jest skrypt `run_hardware_attack.py`, który w czasie rzeczywistym zarządza zarówno hostem, jak i urządzeniem wstrzykującym.

Cykl eksperymentu zarządzany przez kontroler przebiega w trzech fazach:

#### 1. Weryfikacja konfiguracji i generowanie artefaktów
Skrypt ładuje manifest ataku wskazany przez `--config` i weryfikuje jego poprawność. Kontroler upewnia się, że do testu wybrano wyłącznie użytkowników ze zbioru testowego. Następnie skrypt korzysta z mechanizmu **process spawning**, uruchamiając podprocesy wyciągające modele statystyczne oraz centroidy ofiar. Utworzone profile JSON są przesyłane bezpośrednio do Raspberry Pi poprzez standardowe wejście (stdin) po kanale SSH.

#### 2. Macierz prób i wstrzyknięcie fizyczne
Zaimplementowano generator krzyżowej macierzy prób (ang. *Trial Matrix*). Skrypt wylicza pełną siatkę permutacji: każdy wytypowany profil testowy zostaje poddany wielokrotnym próbom z różnymi ziarnami losowości oraz różnymi frazami testowymi `PHRASES`. 

Macierz posiada warunek testowy polegający na syntetycznej próbę kontrolnej stałego tempa (tzw. Dumb Bot Baseline). System w locie generuje profil zrobotyzowany o stałym opóźnieniu (np. 100 ms) i zerowej wariancji, symulując tym samym konwencjonalny atak typu BadUSB / Rubber Ducky. Dostarcza to dane czy system autoryzacyjny odrzuca mechaniczne próby ataku i potwierdza konieczność stosowania syntezy biometrycznej.

Dla każdej wyliczonej próby krzyżowej kontroler wykonuje następujący algorytm:
1. Uruchamia lokalny serwer weryfikujący (`start_verification_server.py`) ładując do pamięci centroid i model tożsamości atakowanej.
2. Po nawiązaniu komunikacji TCP przez serwer nasłuchowy (sygnał `SERVER_READY`), kontroler otwiera kanał SSH i zdalnie uruchamia skrypt Raspberry Pi.
3. Przekazuje do mikrokontrolera identyfikator profilu w formacie JSON, ziarno losowości i treść frazy.
4. Raspberry Pi wpisuje odpowiednie znaki bezpośrednio do wirtualnego systemu plików ConfigFS (`/dev/hidg0`), modulując opóźnienia by zasymulować docelowy ludzki rytm pisania naśladujący cel.

#### 3. Agregacja wyników
Po pomyślnym odebraniu pakietów USB orkiestrator kończy podprocesy ewaluacyjne. Odległość kosinusowa odebranej próbki wraz z informacją o liczbie uderzeń jest zapisywana w formacie JSONL (JSON Lines).

### Skrypty odbiorcze działające na Raspberry PI
Raspberry Pi dzięki wcześniejszej konfiguracji usługi ConfigFS jest rozpoznawany przez stację roboczą jako standardowa klawiatura USB co umożliwia działanie skryptów wykorzystywanych przez `run_hardware_attack.py`

#### Tworzenie raportów HID
Standard USB Human Interface Device (HID) operuje 8-bajtowych strukturach binarnych (raportach). Skrypt `hid_keyboard.py` tłumaczy znaki alfanumeryczne żądanego hasła na format USB dodając do niego klawisze modyfikujące. Następnie raport wysyłany jest do skonfigurowanego pliku znakowego `/dev/hidg0`.

#### Wpisywanie frazy z określonymi opóźnieniami
Program `send_usb_keystrokes.py` odczytuje profil ofiary w formacie JSON i frazę testową. Następnie odtwarza każdy ze znaków frazy stosując odpowiednie opóźnienia.
Ponieważ biometria dynamiki klawiatury opiera się na analizie opóźnień rzędu milisekund, skrypt zaprojektowano z myślą o minimalizacji programowych narzutów systemowych (*software jitter*) oraz ich analizie.

Kluczowe mechanizmy zaimplementowane w egzekutorze to:
- **Synchronizacja Handshake TCP:**
Skrypt nawiązuje połączenie TCP na zdefiniowanym porcie stacji ofiary (`HOST_PORT`). Wysyła sygnał `START_TEST` i czeka na odpowiedź `ACK`. Ma to na celu upewnienie się że system Windows zdążył zainicjalizować niezbędne mechanizmy.
- **Twarde odcięcie sekwencji:**
Skrypt przyjmuje z orkiestratora precyzyjny limit znaków odpowiadający oknu decyzyjnemu aktualnie badanego modelu (`--max-len`). Wstrzykiwana sekwencja zdarzeń jest twardo docinana do tego limitu. Zabezpiecza to środowisko Windows przed groźnym zjawiskiem wpisywania nieprzechwyconych znaków (dangling keystrokes), w którym końcówka zbyt długiej frazy trafiłaby bezpośrednio do systemu po zamknięciu nasłuchu przez serwer weryfikacyjny.
- **Deterministyczny harmonogram:** Skrypt planuje zdarzenia na osi czasowej. Do odliczania wykorzystywana jest funkcja `time.monotonic()`, gwarantująca ścisłą monotoniczność zegara systemowego (odporność na aktualizacje NTP czy przerwania systemowe).
- **Zarządzanie stanem klawiatury:** Algorytm utrzymuje zbiór aktualnie wciśniętych klawiszy (`held`) i w każdym kroku czasowym generuje nowy, skumulowany raport HID. Na koniec zawsze wysyła pusty raport (`EMPTY_REPORT`), symulując fizyczne zwolnienie wszystkich klawiszy.
- **Śledzenie narzutu systemowo-sprzętowego (Hardware & OS Jitter Profiling):** Skrypt diagnozuje każdą operację zapisu. Rejestrowany jest:
    - Czas zaplanowany (`planned_ms`),
    - Czas przed wywołaniem API systemu (`before_ms`),
    - Czas powrotu ze sterownika jądra (`after_ms`)

Ponieważ ewaluacja online (`evaluate_online.py`) synchronizuje osie czasu nadawcy i odbiorcy, wyrównując je do momentu pierwszego naciśnięcia klawisza, system mierzy wyłącznie względny błąd czasowy (zniekształcenie rytmiki wewnątrz wpisywanej sekwencji, w tym przesunięcia naciśnięć i błędy czasu przytrzymania). Z uwagi na brak wspólnego zegara sprzętowego nie jest to bezwzględny pomiar latencji end-to-end. Zebrane dane nie pozwalają również na analityczne wyizolowanie opóźnień wprowadzanych przez samą magistralę USB od narzutów kolejki komunikatów systemu operacyjnego Windows.

### Ocena wyników testu

Podczas fizycznych testów Hardware-in-the-Loop na urządzeniu Raspberry Pi, ostateczny wynik ataku jest wypadkową dwóch niezależnych zmiennych. Jakości modelu matematycznego ataku czyli wynik działania programu `generate_profile.py` oraz narzutu sprzętowego czyli czy jądro systemu Linux, stos USB i sterownik ConfigFS (`send_usb_keystrokes.py`) są w stanie dostarczyć wygenerowane opóźnienia z dokładnością wymaganą przez model weryfikacyjny. Dlatego skrypty analityczne podzielono według kategorii offline gdze badane jest idealne środowisko testowe bez opóźnień stosu HID oraz online gdzie analizowane są wyniki `run_hardware_attack.py`.

#### Ewaluacja offline
Aby odizolować wpływ fizycznego kanału transmisji, opracowano skrypt `evaluate_offline.py`. Przeprowadza on symulację ataku w środowisku pomijającym stos HID oraz serwer nasłuchowy Windows.

##### Procedura ewaluacji

1. **Zabezpieczenie przed wyciekiem:**
Algorytm ładuje profil statystyczny użytkownika. W tworzeniu profilu nie użyto części treningowej modelu weryfikacyjnego
2. **Dynamiczna kalibracja i model referencyjny:**
Skrypt wylicza próg odcięcia (EER Threshold) na podzbiorze kalibracyjnym z manifestu `--config`, a następnie używa modelu wskazanego przez `--model` i funkcji preprocesingu z paczki `shared_logic`.
3. **Generacja:**
Skrypt generuje wyznaczoną liczbę prób wpisania żądanego hasła przez profil ofiary. Używane są dwa tryby generacji:
    - *Baseline*: model uśrednionych czasów uderzeń z nałożonym syntetycznym szumem Gaussa.
    - *Empirical*: model losujący surowe wartości opóźnień bezpośrednio z empirycznego rozkładu list hold/flight wyodrębnionego z ofiary.

Wygenerowane zdarzenia są przekazywane bezpośrednio do warstw wejściowych modelu.

> W obecnej architekturze profil statystyczny napastnika oraz centroid autoryzacyjny powstają na podstawie tego samego zbioru rejestracyjnego (enrollment). Modeluje to wysoce pesymistyczny wariant ataku, w którym zakłada się, że intruz pozyskał z keyloggera dostęp do dokładnie tych samych, historycznych próbek dynamiki, na których wcześniej ofiara trenowała swój profil bezpieczeństwa.

##### Agregacja wyników z użyciem Bootstrappingu
Ponieważ generowany profil ofiary jest niedeterministyczny, pojedynczy wynik podobieństwa kosinusowego jest niemiarodajny. Skrypt zbiera wyniki z całej serii prób dla każdego ziarna, a następnie wylicza statystyki opisowe (wartość minimalną, maksymalną, medianę oraz 5. i 95. percentyl). 

Medianę wyników poddano dodatkowo estymacji przedziałów ufności za pomocą metody iteracyjnego losowania ze zwracaniem (ang. *Bootstrapping*, 1000 iteracji, $\alpha = 0.05$). Skrypt zapisuje też globalny współczynnik `accepted_fraction`, oznaczający odsetek prób offline, które skutecznie przekroczyły wyliczony próg kalibracyjny EER.

#### Ewaluacja online
Ewaluacja polega na precyzyjnym porównaniu tego, co zostało zaplanowane i wysłane z Raspberry Pi, z tym, co fizycznie odebrał serwer nasłuchowy. W tym celu zaimplementowano skrypt `evaluate_online.py`, który jest automatycznie wywoływany przez orkiestrator po każdym zakończonym teście fizycznym.

1. **Synchronizacja czasowa:**
Ponieważ zegary hosta i Raspberry Pi nie są idealnie zsynchronizowane skrypt zmienia oś czasu dla obu śladów (traces) tak, aby moment wciśnięcia pierwszego klawisza znajdował się w punkcie zero (`0 ms`).
2. **Analiza błędów opóźnień:**
Dla każdego wciśniętego klawisza algorytm wylicza różnicę między czasem zamierzonym a czasem faktycznie zarejestrowanym przez `pynput` na Windowsie. Obliczany jest błąd przesunięcia momentu wciśnięcia (`press_error`) oraz błąd czasu przytrzymania klawisza (`hold_error`).
3. **Profilowanie narzutu Raspberry Pi:**
Na podstawie czasów zapisanych przez funkcję zapisu sprzętowego (`write_lateness` i `write_duration`) skrypt ocenia, jak duże opóźnienia wprowadzała sama obsługa wirtualnego systemu plików ConfigFS.
4. **Różnicowa analiza scoringu:**
Skrypt po raz kolejny ładuje sieć neuronową 1D-CNN. Przepuszcza przez nią najpierw wygenerowany idealny rytm, a potem rytm rzeczywiście odebrany przez USB. Różnica w odległości kosinusowej (`score_delta`) stanowi główną wartość tego narzędzia.

> Skrypty orkiestratora mają na stałe włączone zapisywanie surowych śladów. Podczas każdej próby fizycznej system wymusza zapis lokalnego logu odbiorcy (`_receiver.json`) na stacji Windows oraz zdalnego logu nadawcy (`_sender.json`) po stronie urządzenia Raspberry Pi. Logi te są następnie agregowane w katalogu zbiorczym ataku (ATTACK_RESULTS_DIR).

#### Podsumowanie

Dzięki wynikom ze skryptów `evaluate_offline.py` i `evaluate_online.py`, możliwe staje się przeprowadzenie analizy różnicowej. Porównanie statystyk ataku offline ze statystykami ataku online i pozwala określić, w jakim stopniu fizyka urządzenia USB stanowi naturalną obronę przed *spoofingiem*.

#### Zbiorcza analiza przebiegów HIL

Po zakończeniu przebiegów można wygenerować wykresy i tabele podsumowujące wszystkie katalogi `run-*`:

```powershell
.\.venv\Scripts\python.exe 3_spoofing_attack\3_diagnostic_and_analitic\analyze_hil_results.py `
  --results-dir spoofing_results
```

Skrypt zapisuje wykresy PNG (domyślnie 300 DPI), zagregowane `trials_aggregated.csv` oraz `condition_summary.csv` w `spoofing_results\analysis`. Obejmuje rozkłady podobieństwa kosinusowego z progiem, frakcje akceptacji z 95% przedziałami Wilsona, rozkład `score_delta` i wykres zależności `score_delta` od wyniku końcowego. Gdy katalog zawiera różne fingerprinty modeli, raporty wykresów są generowane osobno dla każdego modelu.

Akceptacja jest liczona tylko wśród zakończonych prób; awarie są raportowane osobno i nie są po cichu uznawane za odrzucenia. `score_delta` to różnica podobieństwa kosinusowego między śladem odebranym i zamierzonym, a nie bezpośrednia miara jittera czasowego USB. Bez fizycznych prób autentycznego użytkownika wykresy nie pozwalają oszacować FRR dla prawowitych użytkowników ani pełnej macierzy konfuzji systemu uwierzytelniającego.

### Ograniczenia
#### Brak sprzętowej próby autentycznej

W architekturze badawczej skuteczność ataku ewaluowana jest względem progu (EER) wyliczonego w sposób sterylny na podstawie wektorów zebranych historycznie przez silnik przeglądarki. W ramach przeprowadzanych testów Hardware-in-the-Loop odstąpiono od przeprowadzenia kontrolnej próby fizycznej, w której to prawowity użytkownik (autentyczny człowiek) wpisywałby hasło na klawiaturze wpiętej przez ten sam fizyczny interfejs przekaźnikowy.

Z tego powodu należy interpretować wyniki różnicowe z dużą ostrożnością. Bez przeprowadzenia sprzętowej próby z udziałem autentycznego użytkownika nie można jednoznacznie stwierdzić, czy fizyczny narzut kanału USB stanowi „naturalną obronę” przed spoofingiem, czy jest to wyłącznie wada środowiska, która w warunkach produkcyjnych równie mocno podniosłaby wskaźnik fałszywych odrzuceń (FRR) prawowitych osób. Stosowanie referencyjnego progu odcięcia wyliczonego offline do oceny transmisji fizycznej może prowadzić do zjawiska przesunięcia progu decyzyjnego (ang. Threshold Drift). Weryfikacja tej hipotezy pozostaje obszarem niezbędnym do dalszych badań.

#### Rozbieżność rozkładu długości sekwencji
Zbiór danych wykorzystany do budowy i ewaluacji modelu biometrycznego (pochodzący ze zbioru *Aalto University*) charakteryzuje się dużą wariancją rzeczywistej długości wprowadzanych zdań. W wyizolowanym zbiorze testowym mediana wynosiła zaledwie 46 uderzeń, a wymóg 100 uderzeń spełniało w sposób naturalny jedynie około 1% próbek. 

Tymczasem w fazie ataku Hardware-in-the-Loop, aby zasymulować strumień wejściowy napastnika, testowe frazy statystyczne są twardo docinane do limitów architektonicznych badanych wariantów sieci (60, 80, 100 znaków). Prowadzi to do przesunięcia rozkładu długości (Length Distribution Shift) pomiędzy fazą kalibracji progu EER (gdzie model oceniał naturalne, krótsze sekwencje autentyczne) a fazą ewaluacji fizycznej (gdzie model napotyka pełnowymiarowe macierze). Zjawisko to utrudnia bezpośrednie przypisanie ewentualnego spadku skuteczności systemu wyłącznie narzutom fizycznym stosu USB czy systemowemu jitterowi, nakazując ostrożność w interpretacji porównawczej modelu 100-znakowego z modelami o krótszych oknach decyzyjnych.

#### System obrony
Komendy wykonane dla ESP32-D0WD-V3

```bash
sudo apt update && sudo apt install -y esptool
esptool --port /dev/ttyUSB0 chip_id

curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | sh
sudo mv bin/arduino-cli /usr/local/bin/

arduino-cli version # weryfikacja instalacji arduino-cli

arduino-cli config init
arduino-cli config add board_manager.additional_urls https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32

arduino-cli core list # weryfikacja instalacji esp32:esp32

mkdir -p ~/puf_sketch
cat << 'EOF' > ~/puf_sketch/puf_sketch.ino
#include <Arduino.h>

RTC_NOINIT_ATTR uint8_t puf_sram[128];

void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.print("PUF_DATA:");
  for (int i = 0; i < 128; i++) {
    if (puf_sram[i] < 16) Serial.print("0");
    Serial.print(puf_sram[i], HEX);
  }
  Serial.println();
}

void loop() {
  delay(1000);
}
EOF

arduino-cli compile --fqbn esp32:esp32:esp32 ~/puf_sketch
arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 ~/puf_sketch

sudo apt update && sudo apt install -y python3-serial
```