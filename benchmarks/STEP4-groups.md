# Charsets per screen or group of screens (`train-groups`)

```bash
# one charset per screen
python main.py train-groups samples out/ --pattern 'fk-?.png'
# 2 automatic groups of similar screens
python main.py train-groups samples out/ --pattern 'fk-?.png' --groups 2 --metric perceptual --refine
# groups by hand
python main.py train-groups samples out/ --group-file groups.txt
```

Each group gets its own folder with `charset.model`, all export files and
`simulation/` (reconstructions and `*_screen.bin` / `*_screen.asm` screen maps).
`groups.json` and `groups_report.txt` summarise quality per group.

## Results (fk-1..fk-5, 128 glyphs per charset, seed fixed)

| charsets                    | memory | pixel err % (hamming) | perceptual (hamming) | pixel err % (perceptual+refine) | perceptual (perceptual+refine) |
|-----------------------------|-------:|----------------------:|---------------------:|--------------------------------:|-------------------------------:|
| 1 shared                    | 1 KB   | 15.38                 | 19.31                | 15.97                           | 15.93                          |
| 2 auto groups               | 2 KB   | 14.41                 | 17.84                | 14.72                           | 14.60                          |
| 2 groups, naive split (3+2) | 2 KB   | 14.60                 | 18.37                | 15.01                           | 14.90                          |
| 3 auto groups               | 3 KB   | 13.51                 | 17.16                | 14.21                           | 13.90                          |
| 1 per screen (5)            | 5 KB   | 12.02                 | 15.38                | 12.49                           | 12.37                          |

Auto grouping beats a naive split, but even one charset per screen only reaches ~12% pixel
error: a full 40x24 screen has 960 character cells and only 128 glyphs.

## Mid-screen charset switching (estimate, not implemented)

Switching CHBASE in a display-list interrupt lets each horizontal band of a screen use its own
charset. Quick estimate with one charset per band (Hamming, K-Means):

| band height   | charsets per screen | pixel error % |
|---------------|--------------------:|--------------:|
| 12 char rows  | 2                   | 8.83          |
| 8 char rows   | 3                   | 5.82          |
| 6 char rows   | 4                   | 3.42          |
