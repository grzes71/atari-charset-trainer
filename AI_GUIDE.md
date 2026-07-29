# Atari Charset Trainer — AI Agent Quick Guide

Dokumentacja narzędzia `atari-charset-trainer` przygotowana dla Agentów AI. Opisuje wymagania wejściowe, procedurę generowania zestawu znaków (charset) oraz tworzenia map ekranu i plików wyjściowych dla obrazów.

---

## 1. Przegląd narzędzia

`atari-charset-trainer` to narzędzie do automatycznej generacji optymalnych zestawów znaków (charsetów 4x8 pikseli w trybie Atari ANTIC 4/5, 4 kolory) z zestawu obrazów wejściowych przy użyciu algorytmów grupowania (K-Means / K-Medoids).

---

## 2. Wymagania dotyczące obrazu wejściowego (PNG)

Aby obrazki zostały poprawnie przetworzone, muszą spełniać następujące kryteria:
- **Format**: PNG z paletą indeksowaną (`mode="P"`).
- **Rozdzielczość**: Szerokość podzielna przez 4, wysokość podzielna przez 8 (np. `160x192` pikseli dla 40x24 znaków Atari).
- **Wartości pikseli**: Tylko indeksy `0`, `1`, `2`, `3` (max 4 kolory).
- **Paleta**: Wszystkie pliki PNG w jednym zestawie muszą posiadać **identyczną 4-kolorową paletę** (pierwsze 12 bajtów palety PNG).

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
- `--glyphs 128`: Liczba docelowych znaków (domyślnie: 128).
- `--algorithm kmeans`: Algorytm grupowania (`kmeans` lub `kmedoids`, domyślnie: `kmeans`).
- `--max-iters 100`: Maksymalna liczba iteracji algorytmu (domyślnie: 100).
- `--optimize`: Włącza iteracyjną optymalizację zastępującą nieużywane / rzadkie znaki najsłabiej reprezentowanymi wzorcami.
- `--optimization-threshold 0`: Próg użycia znaku kwalifikujący go do zastąpienia przy `--optimize`.
- `--cost-matrix "0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0"`: Opcjonalna macierz wag błędu palety 4x4.

**Wynik:**
W katalogu `<path/to/output_dir>` powstaje plik `charset.model` (format JSON z danymi bitmap znaków i metadanymi).

---

### Krok 2: Eksport — Generowanie plików wyjściowych charsetu (`export`)

Generuje finalne pliki binarne, asemblerowe i raporty na podstawie wygenerowanego `charset.model`.

```bash
python main.py export <path/to/output_dir>
```

**Wygenerowane pliki w `<path/to/output_dir>`:**
1. `charset.bin` — Surowy plik binarny charsetu (1024 bajty dla 128 znaków, po 8 bajtów na znak; piksele upakowane po 2 bity). Ready-to-use w RAM Atari.
2. `charset.dta` — Definicja charsetu dla asemblera MADS w formacie `dta b(...)`.
3. `charset_mads.asm` — Definicja charsetu dla asemblera MADS w formacie `.byte $XX, ...`.
4. `charset.png` — Obraz podglądowy zestawu znaków (siatka 16 kolumn, przeskalowany x8).
5. `glyph_usage.csv` — Plik CSV ze statystykami użycia i złożoności każdego znaku.
6. `training_report.txt` — Raport podsumowujący błędy rekonstrukcji oraz najczęściej używane znaki.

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

## 4. Pełne przykładowe wywołanie end-to-end

Jeżeli masz katalog z plikami PNG w `./input_images`:

```bash
# 1. Wygeneruj charset (128 znaków, z optymalizacją)
python main.py train ./input_images ./output --glyphs 128 --optimize

# 2. Wyeksportuj charset.bin oraz charset.dta / charset_mads.asm
python main.py export ./output

# 3. Wygeneruj mapy ekranu (screen.bin / screen.asm) i rekonstrukcje obrazów
python main.py simulate ./input_images ./output/charset.model ./simulation
```

---

## 5. Użycie w kodzie Python (Python API)

Agent AI może również wywołać funkcje bezpośrednio z modułów Python:

```python
from dataset import Dataset
from trainer import KMeansTrainer
from metrics import HammingMetric
from exporter import save_model, export_all
from simulator import run_simulation

# Load dataset
dataset = Dataset("./input_images")

# Train
metric = HammingMetric()
trainer = KMeansTrainer(metric, max_iters=100)
glyphs, labels, iters = trainer.train(dataset.blocks, num_glyphs=128)

# Save model & Export
metrics_dict = {"total_blocks": len(dataset.blocks)}
save_model("./output/charset.model", glyphs, dataset.colormap, "kmeans", iters, metrics_dict)
export_all("./output/charset.model", "./output")

# Generate screen maps & simulations
run_simulation("./input_images", "./output/charset.model", "./simulation")
```
