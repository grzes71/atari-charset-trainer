# Fat-pixel glyphs (`--glyph-grid`) for ANTIC 2

Idea: build every glyph from "fat pixels" (e.g. 2x2 screen pixels, a 4x4 grid per 8x8 glyph)
and use inverse video, so one fixed 128-glyph charset can serve many 1-bit images.

A 2x2 grid allows 2^16 = 65536 glyphs (32768 up to inversion), so 128 must be chosen. Compared
choices (`experiments/fat_pixel_charsets.py`, 1-bit samples, 128 glyphs + inverse):

| charset                                             | pixel err % | cross-test (fit one image, test other) |
|-----------------------------------------------------|------------:|----------------------------------------|
| A1: 2x4 grid of 4x2 cells, all 256 patterns (fixed) | 10.34       | 11.56 / 9.27                           |
| A2: 4x2 grid of 2x4 cells, all 256 patterns (fixed) | 11.49       |                                        |
| C: 2x2 grid, fixed (singles + compact pairs)        | 13.35       |                                        |
| **B: 2x2 grid, learned (`--glyph-grid 2x2`)**       | **8.79**    | **10.37 / 8.62**                       |
| D: free glyphs (`--inverse`)                        | 7.09        | 10.21 / 9.63                           |

B generalises to unseen images as well as free glyphs, while keeping the fat-pixel look.

With the tool (5 seeds, `--inverse --glyph-grid 2x2 --restarts 5`): 8.85% pixel error,
perceptual 18.50 (free glyphs with `--inverse`: 7.02% / 15.38).

![comparison](fat-pixel-comparison.png)
![charsets](fat-pixel-charsets.png)
