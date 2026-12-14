# Step 2: perceptual metric

`--metric perceptual` matches blocks to glyphs by comparing *blurred colours* (Gaussian blur,
sigma 1.5 screen pixels, accounting for ANTIC 4/5 pixels being twice as wide) plus a small
exact-pixel term (`--hamming-weight 0.25`). Seeds 0-4, 128 glyphs.

![comparison](step2-comparison.png)

## ANTIC 4/5 (K-Medoids)

| metric      | pixel error % | perceptual error | worst block % |
|-------------|--------------:|-----------------:|--------------:|
| hamming     | 16.24         | 20.52            | 54.4          |
| perceptual  | 17.26         | **17.14** (-16%) | 70.0          |

## ANTIC 2 (K-Means)

| metric      | pixel error % | perceptual error | worst block % |
|-------------|--------------:|-----------------:|--------------:|
| hamming     | 7.78          | 17.08            | 36.3          |
| perceptual  | 8.05          | **16.17** (-5%)  | 45.3          |

## Tuning (ANTIC 4/5, K-Medoids, seeds 0-2)

| blur | hamming weight | pixel % | perceptual | worst block % |
|-----:|---------------:|--------:|-----------:|--------------:|
| 1.0  | 0              | 17.96   | 16.66      | 90.6          |
| 1.0  | 0.25           | 16.93   | 17.56      | 63.5          |
| 1.0  | 1.0            | 16.35   | 18.52      | 58.3          |
| 1.5  | 0              | 19.44   | 16.58      | 95.8          |
| 1.5  | 0.25           | 17.24   | 17.18      | 69.8          |
| 1.5  | 1.0            | 16.45   | 18.35      | 62.5          |
| 2.0  | 0              | 20.23   | 16.90      | 99.0          |
| 2.0  | 0.25           | 17.63   | 17.13      | 70.8          |
| 2.0  | 1.0            | 16.40   | 18.12      | 59.4          |

Trade-off: the perceptual metric keeps overall tone and textures (dithered rays, shading)
closer to the original, at the cost of slightly more exact-pixel mismatches and some worse
single blocks. `--hamming-weight` moves along that trade-off.

Note: the benchmark's `perceptual_error` judge (3x3 box blur on luminance) is related to the
training metric, so judge by the comparison image too, not only by the numbers.
