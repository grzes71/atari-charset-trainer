# Atari Charset Trainer — AI Agent Quick Guide

Dokumentacja narzędzia `atari-charset-trainer` przygotowana dla Agentów AI. Opisuje wymagania wejściowe, procedurę generowania zestawu znaków (charset) oraz tworzenia map ekranu i plików wyjściowych dla obrazów.

---

## 1. Przegląd narzędzia

`atari-charset-trainer` to narzędzie do automatycznej generacji optymalnych zestawów znaków z zestawu obrazów wejściowych przy użyciu algorytmów grupowania (K-Means / K-Medoids), z opcjonalną metryką percepcyjną, dopracowaniem glifów piksel po pikselu, glifami przypiętymi oraz charsetami per ekran / grupa ekranów.

Obsługiwane tryby:
- `antic45` (domyślny): Atari ANTIC 4/5, glify 4x8, 2 bpp, 4 kolory (indeksy 0..3).
- `antic45_strict`: jak `antic45`, ale z bankowaniem PF3 (kody `128..255` to aliasy glifów `0..127`); maksymalnie 128 unikalnych glifów.
- `antic2`: Atari ANTIC 2 / Graphics 0, glify 8x8, 1 bpp, 2 kolory (indeksy 0..1).

---

## 2. Wymagania dotyczące obrazu wejściowego (PNG)

Niezależnie od trybu obrazki muszą spełniać:
- **Format**: PNG z paletą indeksowaną (`mode="P"`).
- **Wysokość**: Podzielna przez 8.
- **Paleta**: Wszystkie pliki PNG w jednym zestawie muszą posiadać identyczną paletę zgodną z trybem.

Wymagania zależne od trybu:
- `antic45`: szerokość podzielna przez 4, wartości pikseli `0..3`, paleta 4-kolorowa (pierwsze 12 bajtów palety PNG).
- `antic2`: szerokość podzielna przez 8, wartości pikseli `0..1`, paleta 2-kolorowa (pierwsze 6 bajtów palety PNG).

---

## 3. Instrukcja krok po kroku (CLI Workflow)

Wszystkie polecenia można uruchamiać na trzy sposoby:
- Jako moduł Pythona: `python -m atari_charset_trainer <subcommand> [options]`
- Za pomocą skryptu głównego: `python main.py <subcommand> [options]`
- Przez punkt wejścia CLI (jeśli zainstalowano pakiet przez `pip`): `atari-charset-trainer <subcommand> [options]`

---

### Krok 1: Trening — Generowanie charsetu (`train`)

Przetwarza obrazki wejściowe z katalogu datasetu i tworzy plik modelu `charset.model`.

```bash
python main.py train <path/to/dataset_dir> <path/to/output_dir> [opcje]
```

**Przydatne argumenty:**
- `--mode antic45|antic2`: Tryb znakowy (`antic45` domyślnie).
- `--glyphs 128`: Liczba docelowych znaków (domyślnie: 128).
- `--algorithm kmeans`: Algorytm grupowania (`kmeans` lub `kmedoids`, domyślnie: `kmeans`).
- `--max-iters 100`: Maksymalna liczba iteracji algorytmu (domyślnie: 100).
- `--optimize`: Włącza iteracyjną optymalizację zastępującą nieużywane / rzadkie znaki najsłabiej reprezentowanymi wzorcami.
- `--optimization-threshold 0`: Próg użycia znaku kwalifikujący go do zastąpienia przy `--optimize`.
- `--metric hamming|perceptual`: `perceptual` porównuje rozmyte kolory bloków (lepsze dla grafiki z ditheringiem); parametry `--blur 1.5`, `--hamming-weight 0.25`. Nie łączy się z `--cost-matrix`.
- `--init kmeans++|random`: wybór glifów startowych (domyślnie `kmeans++`).
- `--restarts N`: N treningów, zachowywany najlepszy (domyślnie 1).
- `--refine`: dopracowanie glifów piksel po pikselu po klasteryzacji (`--refine-passes 5`).
- `--inverse`: tylko `--mode antic2`; glify mogą być użyte w inwersji (kody `128..255` w mapie ekranu, wymaga bitu 1 CHACTL, domyślnie ustawiony).
- `--atari-palette pal|ntsc|PLIK`: paleta Atari do dopasowania kolorów obrazu; wynik w `charset.model` (`atari_colors`) i w `colors.asm` z `export`.
- `--glyph-grid WxH`: uczone glify z „grubych pikseli” WxH (np. `2x2` = siatka 4x4 w glifie 8x8); musi dzielić rozmiar glifu.
- `--pin PLIK`: glify niezmienne (font, HUD) z indeksowanego `.png` lub surowego `.bin`/`.fnt`; zajmują kody od 0.
- `--cost-matrix "0,1;1,0"` lub `"0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0"`: Opcjonalna macierz wag błędu palety (kwadratowa, zgodna z trybem).

**Wynik:**
W katalogu `<path/to/output_dir>` powstaje plik `charset.model` (format JSON z danymi bitmap znaków i metadanymi).

---

### Krok 2: Eksport — Generowanie plików wyjściowych charsetu (`export`)

Generuje finalne pliki binarne, asemblerowe i raporty na podstawie wygenerowanego `charset.model`.

```bash
python main.py export <path/to/output_dir>
```

**Wygenerowane pliki w `<path/to/output_dir>`:**
1. `charset.bin` — Surowy plik binarny charsetu (po 8 bajtów na znak; każdy bajt to jeden wiersz glifu). Dla 128 znaków: 1024 bajty.
2. `charset.dta` — Definicja charsetu dla asemblera MADS w formacie `dta b(...)`.
3. `charset_mads.asm` — Definicja charsetu dla asemblera MADS w formacie `.byte $XX, ...`.
4. `charset.png` — Obraz podglądowy zestawu znaków (siatka 16 kolumn, przeskalowany x8).
5. `glyph_usage.csv` — Plik CSV ze statystykami użycia i złożoności każdego znaku.
6. `training_report.txt` — Raport podsumowujący błędy rekonstrukcji oraz najczęściej używane znaki.
7. `colors.asm` — Wartości rejestrów kolorów Atari (stałe `C_COLBK`, `C_COLPF0`… i procedura `set_colors`).

---

### Krok 3: Symulacja — Mapowanie obrazu na charset i generowanie mapy ekranu (`simulate`)

Generuje mapę ekranu (indeksy znaków) dla każdego obrazu wejściowego oraz obrazy podglądowe rekonstrukcji i błędów.

```bash
python main.py simulate <path/to/dataset_dir> <path/to/output_dir/charset.model> <path/to/simulation_dir>
```

**Wygenerowane pliki w `<path/to/simulation_dir>` dla pliku `obrazek.png`:**
1. `obrazek_screen.bin` — Surowa mapa ekranu (bajtowa): ciąg bajtów będących indeksami znaków (0..127) o rozmiarze `W_blocks * H_blocks` (np. 40x24 = 960 bajtów). Można wgrać bezpośrednio do pamięci obrazu Atari (Display List).
2. `obrazek_screen.asm` — Mapa ekranu w kodzie asemblera MADS (`dta b(...)` wiersz po wierszu).
3. `obrazek_reconstructed.png` — Obraz zrekonstruowany z użyciem wygenerowanego charsetu.
4. `obrazek_original.png` — Kopia obrazu oryginalnego.
5. `obrazek_difference_binary.png` — Obraz z czerwonymi pikselami w miejscach wystąpienia różnic/błędów.
6. `obrazek_difference_heatmap.png` — Mapa ciepła błędów rekonstrukcji.
7. `obrazek_overlay.png` — Obraz oryginalny z nałożonymi różnicami.

---

### Krok opcjonalny: Charsety per ekran / grupa ekranów (`train-groups`)

Dla gry z wieloma ekranami: trenuje osobny charset dla każdego ekranu (domyślnie), dla `--groups N` automatycznie dobranych grup podobnych ekranów albo dla grup z pliku `--group-file` (linie `nazwa: a.png b.png`). Przyjmuje te same opcje co `train` oraz `--pattern` i `--pad`.

```bash
python main.py train-groups <path/to/dataset_dir> <path/to/output_dir> [--groups N | --group-file grupy.txt] [opcje train]
```

**Wynik:** dla każdej grupy katalog `<output_dir>/<grupa>/` z `charset.model`, plikami eksportu (jak w Kroku 2) i `simulation/` z mapami ekranu (`*_screen.bin`, `*_screen.asm`); podsumowanie w `groups.json` i `groups_report.txt`.

### Krok opcjonalny: Pomiar jakości (`benchmark`)

```bash
python main.py benchmark <path/to/dataset_dir> [--pattern '*.png'] [--seeds 0,1,2] [--json wynik.json] [opcje train]
```

Raportuje `pixel_error_pct`, `perceptual_error`, `worst_block_pct` i `unused_glyphs` (mniej = lepiej) dla kilku treningów ze stałymi ziarnami. Służy do porównywania ustawień.

---

## 4. Pełne przykładowe wywołanie end-to-end

Jeżeli masz katalog z plikami PNG w `./input_images`:

```bash
# 1. Wygeneruj charset (128 znaków; zalecane ustawienia dla grafiki z ditheringiem)
python main.py train ./input_images ./output --glyphs 128 --metric perceptual --refine

# 2. Wyeksportuj charset.bin oraz charset.dta / charset_mads.asm
python main.py export ./output

# 3. Wygeneruj mapy ekranu (screen.bin / screen.asm) i rekonstrukcje obrazów
python main.py simulate ./input_images ./output/charset.model ./simulation
```

### Przykład end-to-end dla ANTIC 2 (Graphics 0, 1 bpp)

Jeżeli masz katalog z plikami PNG 1 bpp w `./input_images_1bpp`:

```bash
# 1. Wygeneruj charset ANTIC 2 (8x8, 1 bpp)
python main.py train ./input_images_1bpp ./output_antic2 \
	--mode antic2 \
	--glyphs 128

# 2. Wyeksportuj pliki charsetu
python main.py export ./output_antic2

# 3. Wygeneruj mapy ekranu i rekonstrukcje
python main.py simulate ./input_images_1bpp ./output_antic2/charset.model ./simulation_antic2
```

---

## 5. Użycie w kodzie Python (Python API)

Agent AI może również wywołać funkcje bezpośrednio z modułów Python:

```python
from dataset import Dataset
from fit import fit_charset
from metrics import PerceptualMetric
from exporter import save_model, export_all
from simulator import run_simulation

# Load dataset
dataset = Dataset("./input_images", mode="antic45")

# Train (K-Means + perceptual metric + pixel-level refinement)
metric = PerceptualMetric(dataset.colormap, dataset.palette_size,
                          pixel_aspect=dataset.mode_spec.pixel_aspect)
glyphs, iters = fit_charset(dataset.blocks, metric, 128, algorithm="kmeans", refine=True,
                            palette_size=dataset.palette_size)

# Save model & Export (metric_config lets simulate reuse the same metric)
metrics_dict = {"total_blocks": len(dataset.blocks)}
save_model("./output/charset.model", glyphs, dataset.colormap, "antic45", "kmeans", iters, metrics_dict,
           metric_config=metric.config())
export_all("./output/charset.model", "./output")

# Generate screen maps & simulations
run_simulation("./input_images", "./output/charset.model", "./simulation")
```
