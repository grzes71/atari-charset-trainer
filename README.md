# Atari Charset Trainer (ANTIC 4/5 + ANTIC 2)

Kompletne narzędzie w języku Python 3 przeznaczone do automatycznego generowania optymalnych zestawów znaków (charsets) dla platformy **Atari 8-bit** na podstawie bazy obrazów treningowych.

Obsługiwane tryby:
* **ANTIC 4/5 (GR.12)**: glif 4x8, 2 bpp, 4 kolory (indeksy `0..3`).
* **ANTIC 4/5 strict PF3 banking**: glif 4x8, 2 bpp, sprzętowo-zgodny wariant z bankowaniem kodów `128..255` (ten sam glif co `0..127`, ale bity `11` mapowane na PF3).
* **ANTIC 2 (Graphics 0)**: glif 8x8, 1 bpp, 2 kolory (indeksy `0..1`).

Projekt został zaprojektowany z myślą o maksymalnej elastyczności (wymienne metryki odległości, algorytmy uczące, optymalizatory) oraz pełnej zgodności z ograniczeniami sprzętowymi układu graficznego ANTIC.

**Szybki start (zalecane ustawienia dla grafiki z ditheringiem):**
```bash
python main.py train obrazy/ wynik/ --algorithm kmeans --metric perceptual --refine
python main.py export wynik/
python main.py simulate obrazy/ wynik/charset.model symulacja/
```

---

## Główne cechy

* **Rygorystyczna walidacja danych**:
  * Obsługa wyłącznie indeksowanych plików PNG (tryb `"P"` w Pillow).
  * Walidacja wartości pikseli i palety zależna od trybu (`antic45` lub `antic2`).
  * **Spójność globalnej palety** – automatyczna weryfikacja, czy wszystkie obrazy w datasetu współdzielą ten sam colormap.
  * Walidacja wymiarów zależna od trybu (szerokość wielokrotnością 4 lub 8, wysokość wielokrotnością 8).
* **Wymienne metryki odległości (Similarity Metrics)**:
  * **Odległość Hamminga** – proste porównanie dopasowania pikseli.
  * **Ważona odległość palety** – możliwość zdefiniowania własnej macierzy kosztów przejść między kolorami.
  * **Metryka percepcyjna** (`--metric perceptual`) – porównuje rozmyte kolory bloków, dzięki czemu lepiej zachowuje ton i fakturę obrazów z ditheringiem.
* **Zaawansowane algorytmy klasyfikacji**:
  * **K-Means (Lloyd's)** – każdy piksel glifu przyjmuje kolor o najniższym łącznym koszcie w klastrze (dla Hamminga: głosowanie większościowe); start `kmeans++` lub losowy, opcjonalne restarty.
  * **K-Medoids** – wybór reprezentanta klastra będącego rzeczywistym blokiem z obrazu (optymalizacja czasowo-pamięciowa CLARA dla dużych klastrów).
* **Dopracowanie glifów piksel po pikselu** (`--refine`) – lokalne przeszukiwanie po klasteryzacji, działa z każdą metryką, nigdy nie zwiększa błędu.
* **Glify przypięte** (`--pin`) – font, cyfry lub elementy HUD z pliku `.png` lub `.bin`, które pozostają niezmienione.
* **Charsety per ekran / grupa ekranów** (`train-groups`) – osobny zestaw znaków dla każdego ekranu, automatycznie dobranych grup podobnych ekranów lub grup z pliku.
* **Benchmark jakości** (`benchmark`) – powtarzalny pomiar jakości rekonstrukcji ze stałymi ziarnami losowymi.
* **Iteracyjny optymalizator słabych glifów**:
  * Wykrywanie nieużywanych (`usage_count = 0`) lub rzadko używanych glifów.
  * Zastępowanie ich nowymi wzorcami pobieranymi z najgorzej zrekonstruowanych obszarów datasetu.
* **Dwuetapowy potok (Train & Export)**:
  * Trening zapisuje plik modelu `charset.model` w formacie JSON zawierający pełny stan sieci.
  * Eksport pozwala na szybkie generowanie kodu źródłowego i plików binarnych bez ponownego przeliczania klastrów.
* **Tryb Symulacji (Simulate)**:
  * Rekonstrukcja obrazów z zestawu znaków wraz z zaawansowaną wizualizacją błędów (maski binarne, mapy ciepła, nakładki błędów `overlay.png`).
* **Wielofunkcyjny eksport dla cross-assemblerów**:
  * Gotowe pliki dla popularnego na Atari assemblera **MADS** (`.asm` z dyrektywami `.byte` oraz `.dta` z `dta b(...)`).
  * Czysty plik binarny `.bin` zapakowany sprzętowo (1 lub 2 bity na piksel, zawsze 8 bajtów na znak).

---

## Architektura projektu

Aplikacja ma modularną strukturę zgodną z programowaniem obiektowym (OOP):

```text
blocks.py                 # Podział obrazów na bloki Wx8 i rekonstrukcja obrazu z bloków
glyph.py                  # Reprezentacja pojedynczego glifu (wyliczanie złożoności, mapy krawędzi, histogramu)
dataset.py                # Ładowanie i rygorystyczna walidacja plików PNG
metrics.py                # Definicje metryk odległości (Hamming, Weighted Palette, Perceptual)
trainer.py                # Implementacje algorytmów KMeans i KMedoids (inicjalizacja kmeans++, glify przypięte)
optimizer.py              # Iteracyjny optymalizator słabych/nieużywanych glifów
fit.py                    # Wspólny potok treningu: restarty, --refine, ładowanie glifów przypiętych (--pin)
atari_palette.py          # Dopasowanie kolorów obrazu do palety Atari i rejestrów kolorów (colors.asm)
groups.py                 # Charsety per ekran / grupa ekranów (automatyczne grupowanie, plik grup)
benchmark.py              # Powtarzalny benchmark jakości rekonstrukcji
video_mode.py             # Parametry trybów (szerokość bloku, bpp, proporcje piksela)
simulator.py              # Generowanie plików symulacji i porównań graficznych
exporter.py               # Serializacja modelu JSON oraz eksport do .bin, .asm, .dta, .png
cli.py                    # Konfiguracja parsera linii poleceń (argparse)
main.py                   # Główny skrypt wejściowy (python main.py)
atari_charset_trainer.py  # Punkt wejścia dla modułu (python -m atari_charset_trainer)
tests/                    # Testy jednostkowe
samples/                  # Przykładowe obrazy treningowe (4-kolorowe fk-1..fk-5, 2-kolorowe *-1bit)
benchmarks/               # Wyniki benchmarków i obrazy porównawcze dla kolejnych usprawnień
experiments/              # Eksperymenty poza głównym narzędziem (np. charset uczony gradientowo, wymaga PyTorch)
```

---

## Wymagania i instalacja

Projekt wymaga **Pythona 3.12+** oraz bibliotek **NumPy** i **Pillow**.

### Opcja 1: Uruchamianie bezpośrednie ze źródeł
Ze względu na możliwe ograniczenia polityki bezpieczeństwa (np. AppLocker w Windows) blokujące ładowanie niepodpisanych bibliotek DLL z wirtualnych środowisk w katalogu projektu, zaleca się zainstalowanie bibliotek w środowisku globalnym/użytkownika i uruchamianie skryptu bezpośrednio:

```bash
pip install numpy pillow
python -m atari_charset_trainer --help
# lub: python main.py --help
```

Przetestowanie poprawności instalacji:
```bash
python -m pytest
# lub: python -m unittest discover tests
```

### Opcja 2: Instalacja jako pakiet dystrybucyjny (rekomendowana)
Aplikacja w pełni wspiera standard pakowania `pyproject.toml`. Możesz samodzielnie zbudować paczkę dystrybucyjną `.whl` i zainstalować ją w systemie, co automatycznie wygeneruje polecenie systemowe `atari-charset-trainer`.

1. Zainstaluj narzędzie do budowania pakietów:
   ```bash
   pip install build
   ```
2. Zbuduj dystrybucję w głównym katalogu projektu:
   ```bash
   python -m build
   ```
   *Po zakończeniu procesu w nowo powstałym katalogu `dist/` znajdziesz paczkę `atari_charset_trainer-1.0.0-py3-none-any.whl`.*

3. Zainstaluj wygenerowaną paczkę w systemie:
   ```bash
   pip install dist/atari_charset_trainer-1.0.0-py3-none-any.whl
   ```
   (Alternatywnie do prac rozwojowych możesz zainstalować projekt w trybie edytowalnym bezpośrednio ze źródeł za pomocą `pip install -e .`).

4. Po instalacji aplikację uruchamia się bezpośrednio z linii komend z dowolnej lokalizacji:
   ```bash
   atari-charset-trainer --help
   ```

---

## Przykłady użycia

Narzędzie obsługuje podpolecenia: `train`, `export`, `simulate`, `train-groups` (charsety per ekran / grupa ekranów) oraz `benchmark` (pomiar jakości). Każde polecenie można uruchamiać przez `python -m atari_charset_trainer <subcommand>`, `python main.py <subcommand>` lub zainstalowane polecenie CLI `atari-charset-trainer <subcommand>`.

### Szybkie porównanie trybów

| Tryb CLI | Tryb Atari | Blok glifu | Głębia | Zakres indeksów | Wymagania wejścia PNG | Kodowanie `charset.bin` |
|---|---|---|---|---|---|---|
| `antic45` | ANTIC 4/5 (GR.12) | 4x8 | 2 bpp | `0..3` | szerokość % 4 == 0, wysokość % 8 == 0, paleta 4-kolorowa | 1 bajt na wiersz: 4 piksele po 2 bity |
| `antic45_strict` | ANTIC 4/5 (GR.12, PF3 bank) | 4x8 | 2 bpp | `0..3` | jak `antic45`; dodatkowo max `128` unikalnych glifów | 1 bajt na wiersz: 4 piksele po 2 bity |
| `antic2` | ANTIC 2 (Graphics 0) | 8x8 | 1 bpp | `0..1` | szerokość % 8 == 0, wysokość % 8 == 0, paleta 2-kolorowa | 1 bajt na wiersz: 8 pikseli po 1 bicie |

### 1. Trening (Subcommand: `train`)

Podstawowy trening z algorytmem K-Means i domyślnym rozmiarem zestawu (128 znaków):
```bash
python main.py train ścieżka/do/datasetu/ ścieżka/do/output/
```

Zalecane dla grafiki z ditheringiem (metryka percepcyjna + dopracowanie glifów):
```bash
python main.py train dataset/ output/ --algorithm kmeans --metric perceptual --refine
```

Najważniejsze opcje treningu (dostępne także w `train-groups` i `benchmark`):

| Opcja | Domyślnie | Znaczenie |
|---|---|---|
| `--algorithm kmeans\|kmedoids` | `kmeans` | Algorytm grupowania |
| `--glyphs N` | `128` | Liczba znaków w zestawie (z glifami przypiętymi) |
| `--metric hamming\|perceptual` | `hamming` | `hamming` liczy różne piksele (lub używa `--cost-matrix`); `perceptual` porównuje rozmyte kolory |
| `--blur S` | `1.5` | Metryka percepcyjna: siła rozmycia w pikselach ekranu (0 = brak) |
| `--hamming-weight W` | `0.25` | Metryka percepcyjna: waga dokładnego dopasowania pikseli |
| `--init kmeans++\|random` | `kmeans++` | Wybór glifów startowych (`random` = zachowanie sprzed v1.2.0) |
| `--restarts N` | `1` | N treningów z różnych punktów startowych, zachowywany najlepszy |
| `--refine` | wył. | Dopracowanie glifów piksel po pikselu (`--refine-passes`, domyślnie 5) |
| `--pin PLIK` | brak | Glify niezmienne (font, HUD): indeksowany `.png` w trybie docelowym lub surowy `.bin`/`.fnt`; zajmują kody od 0 |
| `--optimize` | wył. | Zastępowanie słabych glifów (`--optimization-threshold`, `--max-optimization-iters`) |
| `--cost-matrix` | brak | Macierz kosztów dla ważonej odległości palety (nie łączy się z `perceptual`) |
| `--inverse` | wył. | Tylko `antic2`: każdy glif może być użyty także w inwersji (kody `128..255`) |
| `--atari-palette pal\|ntsc\|PLIK` | `pal` | Paleta Atari do zamiany kolorów obrazu na wartości rejestrów (patrz „Kolory Atari” w sekcji Eksport) |
| `--glyph-grid WxH` | brak | Glify z „grubych pikseli” WxH, np. `2x2` (siatka 4x4 w glifie 8x8); glify przypięte bez zmian |

Metryka percepcyjna jest zapisywana w `charset.model`, więc `simulate` używa jej automatycznie.

Trening K-Medoids z włączoną optymalizacją słabych glifów, rozmiarem zestawu 64 znaków i maksymalną liczbą 150 iteracji:
```bash
python main.py train dataset/ output/ \
    --algorithm kmedoids \
    --glyphs 64 \
    --max-iters 150 \
    --optimize \
    --optimization-threshold 1
```

Trening z użyciem **Ważonej odległości palety (Weighted Palette Distance)** za pomocą własnej macierzy kosztów. Format macierzy to wiersze oddzielone średnikami `;`, a wartości w wierszu oddzielone przecinkami `,`:
```bash
python main.py train dataset/ output/ \
    --algorithm kmedoids \
    --glyphs 128 \
    --cost-matrix "0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0" \
    --optimize
```

*Po zakończeniu fazy `train`, w katalogu wyjściowym zostanie wygenerowany plik `charset.model` zawierający strukturę wyuczonego zestawu znaków.*

Tryb **ANTIC 2 / Graphics 0 (1 bpp)** można aktywować parametrem `--mode antic2` (blok 8x8 pikseli, wartości pikseli 0..1):
```bash
python main.py train dataset_1bpp/ output_antic2/ \
  --mode antic2 \
  --glyphs 128
```

W trybie `antic2` możesz również podać macierz kosztów 2x2, np. `--cost-matrix "0,1;1,0"`.

**Inwersja znaków (`--inverse`, tylko `antic2`)**: w ANTIC 2 kody `128..255` wyświetlają glify `0..127` w negatywie (przy ustawionym bicie 1 rejestru CHACTL `$2F3`, domyślnie włączonym przez OS). Z opcją `--inverse` każdy blok jest dopasowywany zarówno do glifu, jak i do jego negatywu, a trening uwzględnia oba warianty. Np. pełny blok 8x8 nie zajmuje osobnego glifu `$FF`, tylko używa spacji w inwersji (kod `$80`). Mapy ekranu zawierają wtedy kody `128..255`. Na próbkach 1-bit (K-Means, 5 ziaren) błąd pikseli spada z 7.8% do 7.0%, a percepcyjny z 17.1 do 15.4; z `--metric perceptual --refine` błąd percepcyjny spada z 15.3 do 13.6.
```bash
python main.py train dataset_1bpp/ output_antic2/ --mode antic2 --inverse
```

**Glify z „grubych pikseli” (`--glyph-grid WxH`)**: każdy uczony glif składa się z komórek WxH pikseli w jednym kolorze, np. `--glyph-grid 2x2` daje siatkę 4x4 w glifie ANTIC 2. Siatka 2x2 ma 32 768 możliwych kształtów (z inwersją), więc trener wybiera 128 najlepiej pasujących do obrazów. Taki zestaw, wyuczony raz na większej bazie obrazów 1-bit, może służyć jako stały charset dla nowych obrazów (wtedy w `train` podaj go przez `--pin`). Na próbkach: 8.9% błędnych pikseli (bez siatki 7.0%), a na obrazie spoza treningu tyle samo co glify dowolne. Szczegóły: `benchmarks/FAT-PIXEL-GRID.md`.
```bash
python main.py train baza_1bpp/ zestaw_2x2/ --mode antic2 --inverse --glyph-grid 2x2 --restarts 5
python main.py export zestaw_2x2/
# nowy obraz ze stałym zestawem: wszystkie 128 glifów przypięte
python main.py train nowe/ wynik/ --mode antic2 --inverse --pin zestaw_2x2/charset.bin
python main.py simulate nowe/ wynik/charset.model symulacja/
```

Tryb **ANTIC 4/5 strict PF3 banking** aktywujesz parametrem `--mode antic45_strict`:
```bash
python main.py train dataset/ output_strict/ \
  --mode antic45_strict \
  --glyphs 128
```
W tym trybie obowiązuje limit `--glyphs <= 128`, ponieważ kody znaków `128..255` są aliasami glifów `0..127` używanymi do wymuszenia wariantu koloru PF3 dla bitów `11`.

### 2. Eksportowanie (Subcommand: `export`)

Odczytuje wcześniej wygenerowany plik `charset.model` w katalogu wyjściowym i generuje w nim zestaw końcowych, gotowych do użycia plików binarnych, plików źródłowych assemblera oraz raportów statystycznych. Umożliwia to natychmiastową generację zasobów sprzętowych bez konieczności ponownego, długotrwałego trenowania klastrów.

Uruchomienie bezpośrednio ze źródeł:
```bash
python main.py export output/
```

Lub po zainstalowaniu jako pakiet:
```bash
atari-charset-trainer export output/
```

**Generowane pliki w katalogu wyjściowym:**
* `charset.bin` – Surowy plik binarny (np. równe 1024 bajty dla 128 glifów). Każdy bajt to jedna linia znaku: `(p0 << 6) | (p1 << 4) | (p2 << 2) | p3`.
* `charset_mads.asm` – Kod źródłowy dla assemblera MADS z definicją znaków przy użyciu dyrektyw `.byte`.
* `charset.dta` – Kod źródłowy z dyrektywami `dta b(...)` w składni MADS.
* `charset.png` – Siatka podglądu zestawu znaków w skali 8x (wyświetlana bez rozmycia krawędzi - Nearest Neighbor).
* `glyph_usage.csv` – Statystyki użycia każdego znaku, jego złożoność i skumulowany błąd rekonstrukcji.
* `training_report.txt` – Szczegółowy raport podsumowujący trening (błędy średnie/maksymalne, nieużywane znaki, top 10 najczęstszych znaków, tekstowy histogram).

**Kolory Atari (`colors.asm`, `atari_colors` w `charset.model`)**: `train` dopasowuje każdy kolor RGB z palety PNG do najbliższego koloru Atari (bajt `barwa*16 + jasność`) i przypisuje go do rejestru używanego przez tryb. `charset.model` zawiera pole `atari_colors` z kolorem RGB, wartością Atari, rejestrem i adresem cienia, a `export` zapisuje `colors.asm` (stałe `C_COLBK`, `C_COLPF0`… oraz procedurę `set_colors`).

| Tryb | Indeks 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `antic45` | COLBK `$2C8` | COLPF0 `$2C4` | COLPF1 `$2C5` | COLPF2 `$2C6` (COLPF3 dla kodów 128..255) |
| `antic45_strict` | COLBK | COLPF0 | COLPF1 i COLPF2 | COLPF3 `$2C7` |
| `antic2` | COLPF2 (tło, też COLBK) | jasność w COLPF1, barwa z COLPF2 | | |

Palety `pal` (domyślna) i `ntsc` są generowane i przybliżone. Dla dokładnego dopasowania podaj plik palety emulatora (768 bajtów, np. eksport z Altirry): `--atari-palette moja.pal`. `export --atari-palette ...` przelicza kolory bez ponownego treningu.

### 3. Symulacja (Subcommand: `simulate`)

Uruchamia rekonstrukcję obrazów wejściowych przy użyciu wygenerowanego zestawu znaków w celu analizy porównawczej i wizualnej oceny jakości dopasowania.

Uruchomienie bezpośrednio ze źródeł:
```bash
python main.py simulate dataset/ output/charset.model symulacja/
```

Lub po zainstalowaniu jako pakiet:
```bash
atari-charset-trainer simulate dataset/ output/charset.model symulacja/
```

**Opis parametrów:**
* `dataset/` – Ścieżka do katalogu zawierającego obrazy źródłowe (pliki indeksowane PNG o spójnej palecie i wymiarach zgodnych z trybem zapisanym w modelu). Mogą to być obrazy treningowe lub nowe pliki testowe.
* `output/charset.model` – Ścieżka do pliku wyuczonego i zapisanego wcześniej modelu JSON.
* `symulacja/` – Katalog wyjściowy, w którym symulator zapisze pliki porównawcze.

**Wizualizacje wygenerowane w folderze symulacji dla każdego obrazu (np. `obraz1.png`):**
* `obraz1_original.png` – Kopia oryginalnego obrazu indeksowanego.
* `obraz1_reconstructed.png` – Obraz zrekonstruowany (złożony wyłącznie ze znaków z nowo wygenerowanego charsetu).
* `obraz1_difference_binary.png` – Maska różnic: zgodne piksele są czarne, a niezgodne jaskrawoczerwone `(255, 0, 0)`.
* `obraz1_difference_heatmap.png` – Mapa ciepła błędów (odcień szarości proporcjonalny do błędu rekonstrukcji piksela).
* `obraz1_overlay.png` – Oryginalny obraz z nałożonym półprzezroczystym (50% opacity) czerwonym podświetleniem miejsc, w których wystąpił błąd dopasowania znaku. Doskonałe narzędzie do dostrajania algorytmu i wag palety!
* `obraz1_screen.bin` – Surowa pamięć ekranu (Screen Memory / Video RAM) w postaci sekwencji bajtów indeksów znaków (1 bajt na blok Wx8, zależnie od trybu). W trybie `antic45_strict` wartości `128..255` oznaczają bank PF3 dla odpowiadających glifów `0..127`.
* `obraz1_screen.asm` – Mapa znakowa ekranu sformatowana wierszami jako kod źródłowy dla MADS z dyrektywami `dta b(...)`.

### 4. Charsety per ekran / grupa ekranów (Subcommand: `train-groups`)

Gra z wieloma ekranami rzadko potrzebuje jednego wspólnego zestawu znaków: każdy ekran (lub grupa podobnych ekranów) może mieć własny charset (1 KB dla 128 znaków).

```bash
# osobny charset dla każdego ekranu
python main.py train-groups dataset/ output_groups/
# 2 automatycznie dobrane grupy podobnych ekranów
python main.py train-groups dataset/ output_groups/ --groups 2 --metric perceptual --refine
# grupy z pliku: każda linia "nazwa: a.png b.png"
python main.py train-groups dataset/ output_groups/ --group-file grupy.txt
```

Każda grupa dostaje własny katalog z `charset.model`, wszystkimi plikami eksportu i katalogiem `simulation/` (rekonstrukcje oraz mapy ekranu `*_screen.bin` / `*_screen.asm`). Podsumowanie jakości: `groups.json` i `groups_report.txt`. Polecenie przyjmuje te same opcje treningu co `train` oraz `--pattern` (wybór plików) i `--pad` (dopełnienie obrazów o wymiarach niepodzielnych przez rozmiar bloku).

### 5. Benchmark jakości (Subcommand: `benchmark`)

Trenuje charset kilka razy ze stałymi ziarnami losowymi i raportuje jakość rekonstrukcji, aby można było porównywać ustawienia i zmiany w algorytmach:

```bash
python main.py benchmark samples --pattern 'fk-?.png' --metric perceptual --refine --seeds 0,1,2,3,4 --json wynik.json
python main.py benchmark samples --mode antic2 --pattern '*1bit.png'
```

Raportowane miary (mniej = lepiej): `pixel_error_pct` (odsetek błędnych pikseli), `perceptual_error` (średnia różnica jasności 0..255 po rozmyciu 3x3, mniej wrażliwa na dithering), `worst_block_pct` (najgorszy blok) i `unused_glyphs`. Obrazy o wymiarach niepodzielnych przez rozmiar bloku są domyślnie dopełniane indeksem 0 (`--no-pad` wyłącza).

Wyniki na obrazach z `samples/` (szczegóły i obrazy porównawcze w `benchmarks/`):

| Ustawienia (ANTIC 4/5, 128 znaków) | Błędne piksele | Błąd percepcyjny |
|---|---:|---:|
| v1.1.1, K-Means | 23.2% | 26.7 |
| v1.1.1, K-Medoids | 16.2% | 20.5 |
| K-Means | 15.4% | 19.2 |
| K-Means + `--metric perceptual --refine` | 16.0% | 15.8 |
| jw. + `train-groups` (charset per ekran) | 12.5% | 12.4 |

Eksperyment z charsetem uczonym gradientowo (`experiments/learned_charset.py`) dał wyniki o ok. 1.5% gorsze i wielokrotnie wolniejsze, dlatego nie jest częścią narzędzia (`benchmarks/STEP5-ml-experiment.md`).

---

## Kompletny przykład przepływu pracy (End-to-End Pipeline)

Załóżmy, że dysponujesz bazą przygotowanych grafik w katalogu `grafiki_wejsciowe/`, w tym plikiem `tlo_gry.png`. Oto jak wygląda pełen proces od uczenia znaków do uzyskania zasobów gry i weryfikacji graficznej:

### Krok 1: Trening modelu
Uruchamiamy uczenie algorytmem K-Means dla 128 znaków z metryką percepcyjną i dopracowaniem glifów (zalecane dla grafiki z ditheringiem):
```bash
atari-charset-trainer train grafiki_wejsciowe/ dane_modelu/ --algorithm kmeans --glyphs 128 --metric perceptual --refine
```
Jeśli gra ma wiele ekranów, zamiast `train` można użyć `train-groups`, które od razu tworzy osobny charset, eksport i mapy ekranu dla każdego ekranu lub grupy ekranów (patrz sekcja 4 powyżej).
**Efekt:** Narzędzie weryfikuje poprawność plików PNG (wymiary, paleta) i generuje plik `dane_modelu/charset.model` w formacie JSON, w którym zapisane są wyuczone wzorce bloków pikseli oraz statystyki.

### Krok 2: Generowanie zasobów sprzętowych
Bezpośrednio z wyuczonego modelu generujemy pliki do włączenia do projektu gry na Atari:
```bash
atari-charset-trainer export dane_modelu/
```
**Efekt:** W folderze `dane_modelu/` pojawiają się:
* `charset.bin` – Surowy plik o rozmiarze dokładnie 1024 bajtów gotowy do wgrania do pamięci RAM komputera Atari.
* `charset_mads.asm` – Kod w formacie assemblera MADS do wstawienia do Twoich plików `.asm` poprzez `.byte`.
* `training_report.txt` – Podsumowanie jakości uczenia.

### Krok 3: Symulacja i ocena dopasowania dla `tlo_gry.png`
Chcemy sprawdzić, jak dokładnie zrekonstruowany zostanie konkretny plik `tlo_gry.png` przy użyciu nowo utworzonego zestawu 128 znaków:
```bash
atari-charset-trainer simulate grafiki_wejsciowe/ dane_modelu/charset.model symulacja_wizualna/
```
**Efekt:** W katalogu `symulacja_wizualna/` powstają pliki analityczne, w tym dla pliku `tlo_gry.png`:
* `tlo_gry_reconstructed.png` – Obraz w skali 1:1 pokazujący dokładnie to, co zobaczy gracz na ekranie Atari.
* `tlo_gry_overlay.png` – Nakładka z zaznaczonymi na czerwono punktami, w których występuje utrata szczegółów. Pozwala to ocenić, czy 128 znaków to wystarczająca liczba, czy też należy powtórzyć uczenie np. z inną metryką wag palety.
* `tlo_gry_screen.bin` – Dane samej pamięci obrazu (Video RAM / Screen Memory) gotowe do załadowania do sekcji ekranu w grze (1 bajt na znak).
* `tlo_gry_screen.asm` – Mapa znakowa ekranu w postaci dyrektyw assemblerowych dla MADS.

---

## Format kodowania znaków (ANTIC 4/5 i ANTIC 2)

Plik `charset.bin` zapisuje każdy znak jako sekwencję 8 bajtów (po 1 bajcie na każdy z 8 wierszy glifu).

W trybie `antic45` (ANTIC 4/5) każda linia zawiera 4 piksele po 2 bity:
* Kolor 0 (tło) $\rightarrow$ `00` (bity)
* Kolor 1 $\rightarrow$ `01` (bity)
* Kolor 2 $\rightarrow$ `10` (bity)
* Kolor 3 $\rightarrow$ `11` (bity)

Bajt linii generowany jest według wzoru:
$$\text{Bajt} = (p_0 \ll 6) \mid (p_1 \ll 4) \mid (p_2 \ll 2) \mid p_3$$

Przykładowo, linia o indeksach pikseli `[0, 2, 1, 3]` zostanie zapisana jako:
$$(0 \ll 6) \mid (2 \ll 4) \mid (1 \ll 2) \mid 3 = \%00100111 = \$27 = 39 \text{ (dec)}$$

W trybie `antic45_strict` znaczenie wartości piksela `3` (bity `11`) zależy od kodu znaku w pamięci ekranu:
* kod znaku `0..127` $\rightarrow$ `11` mapowane do PF2,
* kod znaku `128..255` $\rightarrow$ `11` mapowane do PF3.

Narzędzie realizuje to przez wybór banku kodu ekranu per blok podczas `simulate` (oraz zapisu `*_screen.bin`/`*_screen.asm`), przy zachowaniu maksymalnie 128 unikalnych bitmap glifów.

W trybie `antic2` (ANTIC 2 / Graphics 0) każda linia zawiera 8 pikseli po 1 bicie:
$$\text{Bajt} = (p_0 \ll 7) \mid (p_1 \ll 6) \mid (p_2 \ll 5) \mid (p_3 \ll 4) \mid (p_4 \ll 3) \mid (p_5 \ll 2) \mid (p_6 \ll 1) \mid p_7$$

---

## Najczęstsze błędy wejścia i szybka diagnoza

Poniżej lista problemów, które najczęściej pojawiają się przy uruchamianiu `train`.

1. Komunikat: obraz nie jest w trybie indeksowanym `P`
* Typowy objaw: `Image <nazwa> is not an indexed PNG (mode 'P').`
* Przyczyna: plik PNG jest zapisany jako RGB/RGBA zamiast paletowego.
* Naprawa: przekonwertuj obraz do palety indeksowanej i zapisz ponownie jako PNG.

2. Komunikat: nieprawidłowy rozmiar obrazu
* Typowy objaw: `Invalid image size. Width must be multiple of X. Height must be multiple of 8.`
* Przyczyna: szerokość nie jest wielokrotnością wymaganej wartości trybu.
* Naprawa:
  * dla `--mode antic45`: szerokość musi być podzielna przez 4.
  * dla `--mode antic2`: szerokość musi być podzielna przez 8.
  * w obu trybach: wysokość musi być podzielna przez 8.

3. Komunikat: piksele poza zakresem palety
* Typowy objaw: `Image <nazwa> contains pixel values outside 0..N range.`
* Przyczyna: indeksy pikseli nie pasują do wybranego trybu.
* Naprawa:
  * dla `--mode antic45`: dozwolone tylko `0..3`.
  * dla `--mode antic2`: dozwolone tylko `0..1`.

4. Komunikat: niespójna paleta między obrazami
* Typowy objaw: `Palette mismatch detected in input images.`
* Przyczyna: pliki PNG mają różne wpisy palety (nawet jeśli obraz wizualnie wygląda podobnie).
* Naprawa: ujednolić paletę we wszystkich plikach datasetu przed treningiem.

5. Komunikat: niezgodny rozmiar macierzy kosztów
* Typowy objaw: `cost matrix size ... does not match mode palette size ...`
* Przyczyna: `--cost-matrix` ma zły wymiar dla trybu.
* Naprawa:
  * dla `--mode antic45` podaj macierz 4x4.
  * dla `--mode antic2` podaj macierz 2x2.
  * przykłady: `"0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0"` oraz `"0,1;1,0"`.

6. Komunikat: brak plików PNG w katalogu
* Typowy objaw: `No PNG files found in directory: ...`
* Przyczyna: zła ścieżka datasetu albo brak plików `.png`.
* Naprawa: sprawdź ścieżkę i rozszerzenia plików wejściowych.
