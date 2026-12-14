# Step 3: stronger optimizer

Changes:
* **K-Means update fix**: each glyph pixel now takes the colour with the lowest total cost in
  its cluster (majority vote for Hamming) instead of the rounded mean of palette indices.
  K-Means now converges in ~10-25 iterations instead of always hitting 100.
* **`--init kmeans++`** (new default): starting glyphs spread over different-looking blocks.
* **`--restarts N`**: train N times, keep the lowest total error.
* **`--refine`**: pixel-level local search after clustering. Works with any metric, glyphs are
  not limited to blocks that exist in the images, total error never increases, unused glyphs
  are re-seeded from the worst blocks.
* **`--pin FILE`**: glyphs that must stay unchanged (font, digits, HUD), from an indexed `.png`
  in the target mode or a raw `.bin`/`.fnt` charset. They take character codes 0..F-1.

Seeds 0-4, 128 glyphs. Lower is better.

![comparison](step3-comparison.png)

## ANTIC 4/5 (fk-1..fk-5)

| configuration                                 | pixel error % | perceptual | worst block % | time (s) |
|-----------------------------------------------|--------------:|-----------:|--------------:|---------:|
| v1.1.1 kmeans (baseline)                      | 23.18         | 26.69      | 65.6          | 3.0      |
| v1.1.1 kmedoids (baseline best)               | 16.24         | 20.52      | 54.4          | 0.3      |
| kmeans (fixed update)                         | **15.37**     | 19.23      | **53.8**      | 0.5      |
| kmeans --metric perceptual --refine           | 15.98         | 15.84      | 67.5          | 6.6      |
| same + --restarts 3                           | 15.92         | **15.81**  | 66.9          | 18.5     |

## ANTIC 2 (fk-1bit, jw-1bit)

| configuration                                 | pixel error % | perceptual | worst block % | time (s) |
|-----------------------------------------------|--------------:|-----------:|--------------:|---------:|
| v1.1.1 kmeans (baseline)                      | 7.78          | 17.08      | 36.3          | 0.2      |
| kmeans                                        | **7.76**      | 17.10      | **35.0**      | 0.2      |
| kmeans --metric perceptual --refine           | 8.32          | **15.28**  | 47.5          | 13.4     |

## Recommendation

For dithered/shaded art: `--algorithm kmeans --metric perceptual --refine`. Versus the best
v1.1.1 setting it lowers both pixel error (16.24 -> 15.98) and perceptual error (20.52 -> 15.84,
-23%). For crisp line art where exact pixels matter: plain `--algorithm kmeans`.
Restarts add little on these samples.
