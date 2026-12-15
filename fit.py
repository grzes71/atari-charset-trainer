"""
High-level charset fitting pipeline shared by `train` and `benchmark`:
seeding + clustering (with restarts), optional weak-glyph optimisation, optional
pixel-level refinement, and support for pinned (fixed) glyphs.
"""
import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from blocks import split_to_blocks
from glyph import Glyph
from metrics import DistanceMetric
from optimizer import optimize_charset
from trainer import KMeansTrainer, KMedoidsTrainer, Trainer, check_glyph_grid, project_to_grid
from video_mode import get_mode_spec


def parse_glyph_grid(text: Optional[str]) -> Optional[Tuple[int, int]]:
    """'2x2' -> (2, 2): width x height of a fat pixel in screen pixels. None/'' -> None."""
    if not text:
        return None
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"Invalid glyph grid '{text}', expected WIDTHxHEIGHT such as 2x2.")
    return (w, h)


def make_trainer(algorithm: str, metric: DistanceMetric, max_iters: int, init: str = "kmeans++",
                 glyph_grid: Optional[Tuple[int, int]] = None) -> Trainer:
    if algorithm == "kmeans":
        return KMeansTrainer(metric, max_iters=max_iters, init=init, glyph_grid=glyph_grid)
    if algorithm == "kmedoids":
        return KMedoidsTrainer(metric, max_iters=max_iters, init=init, glyph_grid=glyph_grid)
    raise ValueError(f"Unknown algorithm '{algorithm}'.")


def load_pinned_glyphs(path: str, mode: str) -> np.ndarray:
    """
    Loads glyphs that must be kept unchanged (font, digits, HUD pieces).

    * .png: an indexed image in the target mode; every distinct Wx8 block becomes a
      pinned glyph, in reading order.
    * .bin / .fnt: raw Atari charset data, 8 bytes per glyph (as written by `export`).
    """
    spec = get_mode_spec(mode)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".png":
        with Image.open(path) as img:
            if img.mode != "P":
                raise ValueError(f"Pinned glyph image {path} must be an indexed PNG (mode 'P').")
            data = np.array(img)
        if data.shape[0] % 8 or data.shape[1] % spec.block_width:
            raise ValueError(
                f"Pinned glyph image {path} must be a multiple of {spec.block_width}x8 pixels, got "
                f"{data.shape[1]}x{data.shape[0]}."
            )
        if data.max() >= spec.palette_size:
            raise ValueError(f"Pinned glyph image {path} uses colours outside 0..{spec.palette_size - 1}.")
        blocks = split_to_blocks(data, block_width=spec.block_width)
    else:
        raw = np.frombuffer(open(path, "rb").read(), dtype=np.uint8)
        if len(raw) % 8:
            raise ValueError(f"Charset file {path} size must be a multiple of 8 bytes.")
        bpp = spec.bits_per_pixel
        per_byte = 8 // bpp
        shifts = np.arange(per_byte - 1, -1, -1) * bpp
        pixels = (raw[:, None] >> shifts[None, :]) & ((1 << bpp) - 1)
        blocks = pixels.reshape(-1, 8, per_byte).astype(np.uint8)
    # Unique blocks, keeping first-seen order
    _, first = np.unique(blocks.reshape(len(blocks), -1), axis=0, return_index=True)
    return blocks[np.sort(first)]


def total_error(blocks: np.ndarray, centroids: np.ndarray, metric: DistanceMetric) -> float:
    return float(metric.compute_distances_batch(blocks, centroids).min(axis=1).sum())


def _single_pixel_variants(glyph: np.ndarray, palette_size: int, cell=None) -> np.ndarray:
    """All glyphs that differ from `glyph` in exactly one pixel (or one fat-pixel cell)."""
    h, w = glyph.shape
    cw, ch = cell if cell else (1, 1)
    variants = []
    for r in range(0, h, ch):
        for c in range(0, w, cw):
            for v in range(palette_size):
                if v != glyph[r, c]:
                    g = glyph.copy()
                    g[r:r + ch, c:c + cw] = v
                    variants.append(g)
    return np.array(variants, dtype=np.uint8)


def refine_glyphs(
    blocks: np.ndarray,
    centroids: np.ndarray,
    metric: DistanceMetric,
    palette_size: int,
    n_fixed: int = 0,
    passes: int = 5,
    max_steps_per_glyph: int = 64,
    glyph_grid: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, int]:
    """
    Pixel-level local search. Each pass assigns blocks to their best glyph, re-seeds
    unused glyphs with the worst reconstructed blocks, and then repeatedly applies the
    single-pixel change that lowers each glyph's total error the most. Glyphs are no
    longer limited to blocks that exist in the images (unlike K-Medoids), and the
    search works with any metric, including the perceptual one.

    With glyph_grid the search flips whole fat-pixel cells, so glyphs stay on the grid.

    The total error never increases. Returns (centroids, passes run).
    """
    check_glyph_grid(glyph_grid, centroids.shape[1:])
    cost_matrix = metric.pixel_cost_matrix(palette_size)
    centroids = centroids.copy()
    K = len(centroids)
    done = 0
    for _ in range(passes):
        done += 1
        dists = metric.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        errors = dists[np.arange(len(blocks)), labels]

        # Re-seed unused free glyphs with the worst reconstructed blocks
        usage = np.bincount(labels, minlength=K)
        unused = [j for j in range(n_fixed, K) if usage[j] == 0]
        if unused:
            existing = {c.tobytes() for c in centroids}
            for idx in np.argsort(errors)[::-1]:
                if not unused:
                    break
                cand = project_to_grid(blocks[idx][np.newaxis], cost_matrix, glyph_grid)[0]
                if errors[idx] <= 0:
                    break
                if cand.tobytes() not in existing:
                    centroids[unused.pop()] = cand
                    existing.add(cand.tobytes())
            dists = metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)

        changed = False
        for j in range(n_fixed, K):
            members = blocks[labels == j]
            if len(members) == 0:
                continue
            g = centroids[j].copy()
            cur = float(metric.compute_distances_batch(members, g[np.newaxis]).sum())
            for _ in range(max_steps_per_glyph):
                variants = _single_pixel_variants(g, palette_size, glyph_grid)
                cost = metric.compute_distances_batch(members, variants).sum(axis=0)
                best = int(np.argmin(cost))
                if cost[best] < cur - 1e-9:
                    g = variants[best]
                    cur = float(cost[best])
                    changed = True
                else:
                    break
            centroids[j] = g
        if not changed:
            break
    return centroids, done


def fit_charset(
    blocks: np.ndarray,
    metric: DistanceMetric,
    num_glyphs: int,
    algorithm: str = "kmeans",
    max_iters: int = 100,
    init: str = "kmeans++",
    restarts: int = 1,
    optimize: bool = False,
    optimization_threshold: int = 0,
    max_optimization_iters: int = 10,
    refine: bool = False,
    refine_passes: int = 5,
    fixed_glyphs: Optional[np.ndarray] = None,
    palette_size: Optional[int] = None,
    glyph_grid: Optional[Tuple[int, int]] = None,
    log=None,
) -> Tuple[List[Glyph], int]:
    """Runs the full fitting pipeline. Returns (glyphs, clustering iterations of the best run)."""
    say = log or (lambda *_: None)
    trainer = make_trainer(algorithm, metric, max_iters, init, glyph_grid)
    n_fixed = 0 if fixed_glyphs is None else len(fixed_glyphs)
    if palette_size is None:
        palette_size = max(1, int(np.max(blocks)) + 1)

    best = None
    for r in range(max(1, restarts)):
        glyphs, _, iterations = trainer.train(blocks, num_glyphs, fixed_glyphs=fixed_glyphs)
        centroids = np.array([g.bitmap for g in glyphs], dtype=np.uint8)
        err = total_error(blocks, centroids, metric)
        if restarts > 1:
            say(f"  restart {r + 1}/{restarts}: total error {err:.1f} ({iterations} iterations)")
        if best is None or err < best[0]:
            best = (err, glyphs, iterations)
    _, glyphs, iterations = best

    if optimize:
        if n_fixed:
            say("  note: --optimize is skipped with pinned glyphs; use --refine instead")
        else:
            glyphs, _ = optimize_charset(
                blocks, glyphs, trainer,
                threshold=optimization_threshold,
                max_optimization_iters=max_optimization_iters,
            )

    if refine:
        centroids = np.array([g.bitmap for g in glyphs], dtype=np.uint8)
        before = total_error(blocks, centroids, metric)
        centroids, passes = refine_glyphs(
            blocks, centroids, metric, palette_size, n_fixed=n_fixed, passes=refine_passes,
            glyph_grid=glyph_grid,
        )
        after = total_error(blocks, centroids, metric)
        say(f"  refinement: total error {before:.1f} -> {after:.1f} in {passes} passes")
        labels = np.argmin(metric.compute_distances_batch(blocks, centroids), axis=1)
        glyphs = trainer._create_glyphs(blocks, centroids, labels)

    return glyphs, iterations
