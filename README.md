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

Dodatkowo generowany jest plik `meta.joblib`, przechowujący parametry skalowania Z-score (`mean`, `std`) wyliczone wyłącznie na bazie zbioru treningowego oraz listy identyfikatorów użytkowników dla każdego z trzech podzbiorów.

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

Po zakończeniu treningu warstwa `CosineClassifier` (wraz z wagami przypisanymi do użytkowników treningowych) jest odrzucana. Na dysku zapisywany jest wyłącznie wyizolowany ekstraktor cech (`typing_encoder.keras`), gotowy do przeprowadzania ewaluacji w zbiorze otwartym oraz integracji z docelowym systemem detekcji i spoofingu.

### Ewaluacja w zbiorze otwartym (Open-Set Evaluation) i metryki biometryczne

Ewaluacja modelu realizowana jest przez funkcje `evaluate_open_set` i `evaluate_dataset` na zbiorze osób, które nie brały udziału w fazie uczenia. W zależności od etapu badań procedura korzysta z dwóch niezależnych zbiorów:
- `eval_val.npz`: podczas automatycznego przeszukiwania przestrzeni hiperparametrów (run_model_sweep.py),
- `eval_test.npz`: podczas końcowej ewaluacji wybranego modelu z estymacją przedziałów ufności metodą bootstrap.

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
  Wyznacza punkt na krzywej ROC, w którym współczynniki FAR (False Acceptance Rate) i FRR (False Rejection Rate) stają się sobie równe. Im niższa wartość EER, tym lepsza zdolność dyskryminacyjna.
* **$FRR_{FAR=1\%}$ oraz $FRR_{FAR=0.1\%}$:**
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

- **Izolacja pamięci**: Aby zapobiec fragmentacji i wyciekom pamięci GPU/RAM podczas treningu zastosowano wzorzec process spawning. Skrypt `run_model_sweep.py` za pomocą biblioteki subprocess wywołuje procesy uczące. Po zakończeniu zadania przez każdy podproces pamięć jest systemowo i całkowicie zwalniana.

- **Zapis konfiguracji modelu**: Skrypt przydziela każdemu trenowanemu wariantowi unikalny identyfikator skrótu na podstawie konfiguracji `config_id`. Model zapisywany jest do `encoder_<config_id>.keras`. Tworzony jest też plik opisujący parametry `config_<config_id>.json` zawierający między innymi `MAX_SECTION_LEN` i `EMBEDDING_DIM`.
- **Zapis danych**: Na podstawie identyfikatora `config_id` generowany jest plik `curves_<config_id>.json` zawierający punkty krzywych ROC, DET i CMC do celu analizy wyników
