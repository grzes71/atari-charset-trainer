import sys, itertools, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import Dataset
from metrics import HammingMetric, InverseAwareMetric
from benchmark import evaluate_charset
from fit import fit_charset

def grid_glyph(bits, cols, rows):
    """bits: sequence of cols*rows 0/1 -> 8x8 glyph with cells of (8/cols)x(8/rows)."""
    cw, ch = 8 // cols, 8 // rows
    g = np.zeros((8, 8), np.uint8)
    for i, b in enumerate(bits):
        r, c = divmod(i, cols)
        g[r*ch:(r+1)*ch, c*cw:(c+1)*cw] = b
    return g

def full_cover(cols, rows):
    """All 2^(cols*rows) patterns up to inversion: keep the one with fewer set cells (ties: pattern without cell 0)."""
    n = cols * rows; keep = []
    for v in range(2 ** n):
        inv = (2 ** n - 1) ^ v
        if v < inv: keep.append(v)
    keep.sort(key=lambda v: (bin(v).count('1'), v))
    return np.array([grid_glyph([(v >> i) & 1 for i in range(n)], cols, rows) for v in keep])

def fixed_2x2():
    """Space + 16 single cells + the most compact 2-cell pairs (adjacent first) -> 128."""
    cells = [(r, c) for r in range(4) for c in range(4)]
    out = [np.zeros(16, int)]
    for i in range(16):
        b = np.zeros(16, int); b[i] = 1; out.append(b)
    pairs = sorted(itertools.combinations(range(16), 2),
                   key=lambda p: (abs(cells[p[0]][0]-cells[p[1]][0]) + abs(cells[p[0]][1]-cells[p[1]][1]), p))
    for a, b in pairs[:128 - len(out)]:
        v = np.zeros(16, int); v[a] = v[b] = 1; out.append(v)
    return np.array([grid_glyph(b, 4, 4) for b in out])

def cell_sums(blocks):
    return blocks.reshape(len(blocks), 4, 2, 4, 2).sum(axis=(2, 4)).reshape(len(blocks), 16)  # 0..4

def learned_2x2(blocks, k=128, iters=60, restarts=5, seed=0):
    """K-Means in the 'fat pixel' family with inverse video; glyph 0 fixed to space. Exact majority-vote update."""
    rng = np.random.default_rng(seed)
    S = cell_sums(blocks).astype(float)          # (N,16)
    best = None
    for _ in range(restarts):
        G = (S[rng.choice(len(S), k, replace=False)] >= 2).astype(float); G[0] = 0
        for _ in range(iters):
            # cost(block, g) = sum_c g? 4-s : s ; inverse: s -> 4-s
            cn = S @ (1 - 2 * G.T) + G.sum(1)[None] * 4
            ci = (4 - S) @ (1 - 2 * G.T) + G.sum(1)[None] * 4
            c = np.minimum(cn, ci); lab = c.argmin(1)
            inv = ci[np.arange(len(S)), lab] < cn[np.arange(len(S)), lab]
            A = np.where(inv[:, None], 4 - S, S)
            newG = G.copy()
            for j in range(1, k):
                m = lab == j
                if m.any(): newG[j] = (A[m].mean(0) > 2).astype(float)
                else: newG[j] = (S[rng.integers(len(S))] >= 2)
            if np.array_equal(newG, G): break
            G = newG
        err = c.min(1).sum()
        if best is None or err < best[0]: best = (err, G.copy())
    return np.array([grid_glyph(g.astype(np.uint8), 4, 4) for g in best[1]])

def evaluate(ds, glyphs):
    m = InverseAwareMetric(HammingMetric())
    ev = evaluate_charset(ds, glyphs, m)
    return ev['pixel_error_pct'], ev['perceptual_error'], [i.pixel_error_pct for i in ev['images']]

if __name__ == '__main__':
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'samples')
    ds = Dataset(root, mode='antic2', pad=True, pattern='*1bit.png')
    names = ds.filenames
    sets = {
        'A1 siatka 2x4 (komórki 4x2), pełne pokrycie': full_cover(2, 4),
        'A2 siatka 4x2 (komórki 2x4), pełne pokrycie': full_cover(4, 2),
        'C  siatka 2x2, stały zestaw': fixed_2x2(),
        'B  siatka 2x2, dobrana do obrazów': learned_2x2(ds.blocks),
    }
    np.random.seed(0)
    g, _ = fit_charset(ds.blocks, InverseAwareMetric(HammingMetric()), 128)
    sets['D  wyuczony (obecne narzędzie, --inverse)'] = np.array([x.bitmap for x in g])
    for k, v in sets.items():
        assert len(v) == 128, (k, len(v))
        p, q, per = evaluate(ds, v)
        print(f"{k:<46} glyphs={len(v)} pixel={p:5.2f}% perc={q:5.2f}  " + "  ".join(f"{n}={e:.2f}%" for n, e in zip(names, per)))
    # cross-validation for data-fitted sets: fit on one image, test on the other
    for tr, te in ((0, 1), (1, 0)):
        dtr, dte = ds.subset([tr]), ds.subset([te])
        b = learned_2x2(dtr.blocks)
        np.random.seed(0); g, _ = fit_charset(dtr.blocks, InverseAwareMetric(HammingMetric()), 128)
        d = np.array([x.bitmap for x in g])
        print(f"cross fit {names[tr]} -> test {names[te]}: B={evaluate(dte, b)[0]:.2f}%  D={evaluate(dte, d)[0]:.2f}%  A1={evaluate(dte, sets['A1 siatka 2x4 (komórki 4x2), pełne pokrycie'])[0]:.2f}%")
    pass
