# Baseline benchmark (v1.1.1 trainer)

Produced with the `benchmark` command, 128 glyphs, seeds 0-4, default 100 iterations.
Lower is better. Full per-seed and per-image numbers are in the JSON files next to this one.

```bash
python main.py benchmark samples --pattern 'fk-?.png' --algorithm kmedoids --seeds 0,1,2,3,4
python main.py benchmark samples --mode antic2 --pattern '*1bit.png' --seeds 0,1,2,3,4
```

## ANTIC 4/5 (fk-1..fk-5, 5 screens, 4800 blocks)

| algorithm         | pixel error % | perceptual error | worst block % | unused glyphs | time (s) |
|-------------------|--------------:|-----------------:|--------------:|--------------:|---------:|
| kmeans            | 23.18 ± 1.35  | 26.69 ± 0.39     | 65.6          | 6.6           | 3.0      |
| kmeans --optimize | 23.97 ± 1.13  | 26.22 ± 0.76     | 66.9          | 4.6           | 32.7     |
| kmedoids          | 16.24 ± 0.12  | 20.52 ± 0.16     | 54.4          | 0.0           | 0.3      |
| kmedoids --optimize | 16.24 ± 0.12 | 20.52 ± 0.16    | 54.4          | 0.0           | 0.3      |

## ANTIC 2 (fk-1bit, jw-1bit padded to 176 lines, 1880 blocks)

| algorithm         | pixel error % | perceptual error | worst block % | unused glyphs | time (s) |
|-------------------|--------------:|-----------------:|--------------:|--------------:|---------:|
| kmeans            | 7.78 ± 0.05   | 17.08 ± 0.18     | 36.3          | 0.0           | 0.2      |
| kmeans --optimize | 7.78 ± 0.05   | 17.08 ± 0.18     | 36.3          | 0.0           | 0.2      |
| kmedoids          | 8.34 ± 0.10   | 18.12 ± 0.26     | 37.8          | 0.2           | 0.2      |
| kmedoids --optimize | 8.34 ± 0.10 | 18.11 ± 0.26     | 37.8          | 0.0           | 0.2      |

## Observations

* In 4-colour mode K-Means never converges (always hits 100 iterations) and is clearly worse
  than K-Medoids. Its update step averages palette indices and rounds them, which treats
  colours as if index 2 were "between" 1 and 3. For Hamming distance the exact best glyph
  pixel is the most frequent colour in the cluster (a majority vote), not the rounded mean.
* In 2-colour mode rounding the mean *is* a majority vote, which is why K-Means wins there.
* The `--optimize` pass barely changes the result and costs 10x the time for K-Means.
