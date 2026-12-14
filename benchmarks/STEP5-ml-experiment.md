# Step 5: ML experiment (learned charset)

Script: `experiments/learned_charset.py` (needs `pip install torch`; not a dependency of the tool).

## Approach

Glyph pixels hold logits over the 4 palette colours. Softmax gives "soft" glyphs that are
rendered to RGB and blurred exactly like the perceptual metric. Every block is softly assigned
to all glyphs (soft-min over distances), the loss is the soft-min distance, and Adam trains the
logits on mini-batches of 2048 blocks. Both temperatures are annealed so glyphs and assignments
harden over time. Unused glyphs are re-seeded from the worst blocks every 100 steps. At the end
every pixel snaps to its most likely colour, then the standard `--refine` pass polishes it.

## Results (fk-1..fk-5, 128 glyphs, perceptual metric; total = training objective, lower is better)

| method                                         | total error | pixel % | perceptual | time  |
|------------------------------------------------|------------:|--------:|-----------:|------:|
| K-Means + perceptual + refine (step 3)         | **17155**   | **15.88** | **15.66** | 8 s   |
| learned, init from K-Means, 1500 steps         | 18348       | 17.04   | 16.89      | 29 s  |
|   + refine                                     | 17599       | 16.41   | 16.12      | 29 s  |
| learned, random init, 4000 steps               | 17834       | 16.62   | 16.47      | 102 s |
|   + refine                                     | 17431       | 16.22   | 16.09      | 102 s |
| (first try, no re-seeding: 57 dead glyphs)     | 19836       | 18.18   | 18.34      | 31 s  |

Seed 1 gave the same picture (learned+refine 16.29% / 16.00 vs reference 15.85% / 15.82).

## Conclusion

The learned charset comes close but stays about 1.5% worse on the objective and is 4-13x
slower. Picking glyphs is a discrete problem and the direct pixel search in `--refine`
already optimises the same objective exactly, so gradient descent on a relaxed version does
not add anything here. Not merged into the main tool. Larger gains are available from more
charsets (per screen, groups, or mid-screen switching), see `STEP4-groups.md`.
