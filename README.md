# Atari ANTIC 4/5 Charset Trainer

Kompletne narzędzie w języku Python 3 przeznaczone do automatycznego generowania optymalnych zestawów znaków (charsets) dla platformy **Atari 8-bit (tryb tekstowy ANTIC 4/5 / GR.12)** na podstawie bazy obrazów treningowych.

Projekt został zaprojektowany z myślą o maksymalnej elastyczności (wymienne metryki odległości, algorytmy uczące, optymalizatory) oraz pełnej zgodności z ograniczeniami sprzętowymi układu graficznego ANTIC.

---

## Główne cechy

* **Rygorystyczna walidacja danych**:
  * Obsługa wyłącznie indeksowanych plików PNG (tryb `"P"` w Pillow).
  * Dokładnie 4 wpisy w palecie (indeksy `0`, `1`, `2`, `3`).
  * **Spójność globalnej palety** – automatyczna weryfikacja, czy wszystkie obrazy w datasetu współdzielą ten sam colormap.
  * Walidacja wymiarów (szerokość wielokrotnością 4, wysokość wielokrotnością 8).
* **Wymienne metryki odległości (Similarity Metrics)**:
  * **Odległość Hamminga** – proste porównanie dopasowania pikseli.
  * **Ważona odległość palety** – możliwość zdefiniowania własnej macierzy kosztów przejść między kolorami.
* **Zaawansowane algorytmy klasyfikacji**:
  * **K-Means (Lloyd's)** – z kwantyzacją centroidów zmiennoprzecinkowych do dyskretnych indeksów (`0..3`) po każdym kroku aktualizacji.
  * **K-Medoids** – wybór reprezentanta klastra będącego rzeczywistym blokiem z obrazu (optymalizacja czasowo-pamięciowa CLARA dla dużych klastrów).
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
  * Czysty plik binarny `.bin` zapakowany sprzętowo (2 bity na piksel, 8 bajtów na znak).

---

## Architektura projektu

Aplikacja ma modularną strukturę zgodną z programowaniem obiektowym (OOP):

```text
blocks.py                 # Podział obrazów na bloki 4x8 i rekonstrukcja obrazu z bloków
glyph.py                  # Reprezentacja pojedynczego glifu (wyliczanie złożoności, mapy krawędzi, histogramu)
dataset.py                # Ładowanie i rygorystyczna walidacja plików PNG
metrics.py                # Definicje metryk odległości (Hamming, Weighted Palette)
trainer.py                # Implementacje algorytmów KMeans i KMedoids
optimizer.py              # Iteracyjny optymalizator słabych/nieużywanych glifów
simulator.py              # Generowanie plików symulacji i porównań graficznych
exporter.py               # Serializacja modelu JSON oraz eksport do .bin, .asm, .dta, .png
cli.py                    # Konfiguracja parsera linii poleceń (argparse)
main.py                   # Główny skrypt wejściowy (python main.py)
atari_charset_trainer.py  # Punkt wejścia dla modułu (python -m atari_charset_trainer)
tests/                    # Testy jednostkowe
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

Narzędzie obsługuje trzy główne podpolecenia: `train`, `export` oraz `simulate`. Każde polecenie można uruchamiać przez `python -m atari_charset_trainer <subcommand>`, `python main.py <subcommand>` lub zainstalowane polecenie CLI `atari-charset-trainer <subcommand>`.

### 1. Trening (Subcommand: `train`)

Podstawowy trening z algorytmem K-Means i domyślnym rozmiarem zestawu (128 znaków):
```bash
python main.py train ścieżka/do/datasetu/ ścieżka/do/output/
```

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
* `dataset/` – Ścieżka do katalogu zawierającego obrazy źródłowe (pliki indeksowane PNG o spójnej palecie i wymiarach 4x8). Mogą to być obrazy treningowe lub nowe pliki testowe.
* `output/charset.model` – Ścieżka do pliku wyuczonego i zapisanego wcześniej modelu JSON.
* `symulacja/` – Katalog wyjściowy, w którym symulator zapisze pliki porównawcze.

**Wizualizacje wygenerowane w folderze symulacji dla każdego obrazu (np. `obraz1.png`):**
* `obraz1_original.png` – Kopia oryginalnego obrazu indeksowanego.
* `obraz1_reconstructed.png` – Obraz zrekonstruowany (złożony wyłącznie ze znaków z nowo wygenerowanego charsetu).
* `obraz1_difference_binary.png` – Maska różnic: zgodne piksele są czarne, a niezgodne jaskrawoczerwone `(255, 0, 0)`.
* `obraz1_difference_heatmap.png` – Mapa ciepła błędów (odcień szarości proporcjonalny do błędu rekonstrukcji piksela).
* `obraz1_overlay.png` – Oryginalny obraz z nałożonym półprzezroczystym (50% opacity) czerwonym podświetleniem miejsc, w których wystąpił błąd dopasowania znaku. Doskonałe narzędzie do dostrajania algorytmu i wag palety!
* `obraz1_screen.bin` – Surowa pamięć ekranu (Screen Memory / Video RAM) w postaci sekwencji bajtów indeksów znaków (1 bajt na blok 4x8). Gotowa do bezpośredniego wczytania do komputera Atari.
* `obraz1_screen.asm` – Mapa znakowa ekranu sformatowana wierszami jako kod źródłowy dla MADS z dyrektywami `dta b(...)`.

---

## Kompletny przykład przepływu pracy (End-to-End Pipeline)

Załóżmy, że dysponujesz bazą przygotowanych grafik w katalogu `grafiki_wejsciowe/`, w tym plikiem `tlo_gry.png`. Oto jak wygląda pełen proces od uczenia znaków do uzyskania zasobów gry i weryfikacji graficznej:

### Krok 1: Trening modelu
Uruchamiamy uczenie algorytmem K-Medoids dla 128 znaków, z włączoną optymalizacją słabo używanych klastrów:
```bash
atari-charset-trainer train grafiki_wejsciowe/ dane_modelu/ --algorithm kmedoids --glyphs 128 --optimize
```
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

## Format kodowania znaków (Atari ANTIC 4/5)

Plik `charset.bin` zapisuje każdy znak jako sekwencję 8 bajtów (8 linii po 4 piksele). Każdy piksel zajmuje 2 bity:
* Kolor 0 (tło) $\rightarrow$ `00` (bity)
* Kolor 1 $\rightarrow$ `01` (bity)
* Kolor 2 $\rightarrow$ `10` (bity)
* Kolor 3 $\rightarrow$ `11` (bity)

Bajt linii generowany jest według wzoru:
$$\text{Bajt} = (p_0 \ll 6) \mid (p_1 \ll 4) \mid (p_2 \ll 2) \mid p_3$$

Przykładowo, linia o indeksach pikseli `[0, 2, 1, 3]` zostanie zapisana jako:
$$(0 \ll 6) \mid (2 \ll 4) \mid (1 \ll 2) \mid 3 = \%00100111 = \$27 = 39 \text{ (dec)}$$
