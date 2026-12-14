"""
Experiment: learn a charset by gradient descent (needs PyTorch: pip install torch).

Not part of the main tool. Kept to reproduce the comparison in
benchmarks/STEP5-ml-experiment.md.

Model:
  * Each glyph pixel holds logits over the palette; softmax (with a temperature that is
    annealed towards 0) gives a "soft" glyph that is a mix of colours.
  * Soft glyphs are rendered to RGB and blurred exactly like PerceptualMetric, so the
    loss is the same blurred-colour distance plus the expected Hamming term.
  * Every block is softly assigned to all glyphs (soft-min over distances, temperature
    annealed), so gradients reach every glyph; glyphs that no block uses are re-seeded
    from the worst reconstructed blocks every 100 steps.
  * At the end each pixel snaps to its most likely colour and the standard pixel-level
    refinement (fit.refine_glyphs) polishes the result.

Usage:
  python experiments/learned_charset.py samples --pattern 'fk-?.png' --seed 0 --steps 4000
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import evaluate_charset  # noqa: E402
from dataset import Dataset  # noqa: E402
from fit import fit_charset, refine_glyphs, total_error  # noqa: E402
from metrics import PerceptualMetric  # noqa: E402


def _blur(x, kv, kh):
    def axis(t, k, dim):
        n = t.shape[dim]
        out = 0
        for i, w in enumerate(k):
            idx = torch.clamp(torch.arange(n) + i - len(k) // 2, 0, n - 1)
            out = out + w * t.index_select(dim, idx)
        return out
    return axis(axis(x, kv, 1), kh, 2)


def learn_charset(blocks, metric: PerceptualMetric, num_glyphs, steps=4000, lr=0.03, batch=2048,
                  init_centroids=None, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    P = metric.palette_size
    N = len(blocks)
    K = num_glyphs
    pixels = blocks.shape[1] * blocks.shape[2]
    pal = torch.tensor(metric._rgb, dtype=torch.float32)
    kv = torch.tensor(metric._kernel_v)
    kh = torch.tensor(metric._kernel_h)
    feats = torch.tensor(metric.transform(blocks), dtype=torch.float32)
    onehot = torch.nn.functional.one_hot(torch.tensor(blocks.astype(np.int64)), P).float().reshape(N, -1)

    def to_logits(c):
        return torch.nn.functional.one_hot(torch.tensor(c.astype(np.int64)), P).float() * 3.0

    start = init_centroids if init_centroids is not None else blocks[np.random.choice(N, K, replace=False)]
    logits = torch.nn.Parameter(to_logits(start))
    opt = torch.optim.Adam([logits], lr=lr)

    def distances(idx, gt):
        G = torch.softmax(logits / gt, dim=-1)
        gf = _blur(G @ pal, kv, kh).reshape(K, -1)
        d = torch.cdist(feats[idx], gf, p=1) / 3.0
        return d + metric.hamming_weight * (pixels - onehot[idx] @ G.reshape(K, -1).T)

    for step in range(steps):
        frac = step / steps
        tau = 2.0 * (0.01) ** frac      # assignment temperature 2.0 -> 0.02
        gt = 1.0 * (0.05) ** frac       # glyph temperature 1.0 -> 0.05
        idx = torch.randint(0, N, (batch,))
        D = distances(idx, gt)
        loss = (-tau * torch.logsumexp(-D / tau, dim=1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 99 and frac < 0.8:
            with torch.no_grad():
                sub = torch.randint(0, N, (4096,))
                D = distances(sub, gt)
                use = torch.bincount(D.argmin(1), minlength=K)
                dead = (use == 0).nonzero().flatten()
                if len(dead):
                    worst = sub[D.min(1).values.argsort(descending=True)[:len(dead)]]
                    logits.data[dead] = to_logits(blocks[worst.numpy()])
    return logits.argmax(-1).numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--pattern", default="*.png")
    ap.add_argument("--mode", default="antic45", choices=["antic45", "antic2"])
    ap.add_argument("--glyphs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", choices=["random", "kmeans"], default="random")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)

    ds = Dataset(args.dataset, mode=args.mode, pad=True, pattern=args.pattern)
    metric = PerceptualMetric(ds.colormap, ds.palette_size, pixel_aspect=ds.mode_spec.pixel_aspect)
    np.random.seed(args.seed)
    t0 = time.time()
    init = None
    if args.init == "kmeans":
        g, _ = fit_charset(ds.blocks, metric, args.glyphs, algorithm="kmeans")
        init = np.array([x.bitmap for x in g])
    learned = learn_charset(ds.blocks, metric, args.glyphs, steps=args.steps, lr=args.lr,
                            init_centroids=init, seed=args.seed)
    refined, _ = refine_glyphs(ds.blocks, learned, metric, ds.palette_size)
    seconds = time.time() - t0
    for name, c in (("learned", learned), ("learned+refine", refined)):
        ev = evaluate_charset(ds, c, metric)
        print(f"{name:<16} total={total_error(ds.blocks, c, metric):.0f} pixel={ev['pixel_error_pct']:.2f}% "
              f"perceptual={ev['perceptual_error']:.2f} unused={ev['unused_glyphs']} time={seconds:.0f}s")


if __name__ == "__main__":
    main()
