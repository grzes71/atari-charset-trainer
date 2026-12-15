"""
Reproducible quality benchmark for charset training.

Trains a charset on a dataset several times with fixed random seeds and reports
how well the resulting charset reconstructs every image. The numbers are meant to
be compared between versions of the trainer, so every quality change can be
measured against the same baseline.

Reported measures (lower is better):
  * pixel_error_pct     - share of pixels whose palette index differs after reconstruction.
  * perceptual_error    - mean absolute luminance difference (0..255) between the
                          original and the reconstruction after both are blurred with a
                          3x3 box filter. This approximates "how it looks from a
                          distance" and is forgiving to dither patterns that are
                          rendered slightly differently.
  * worst_block_pct     - pixel error of the worst reconstructed block, in percent.
  * unused_glyphs       - glyphs that no block maps to (wasted charset slots).
"""
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from blocks import reconstruct_from_blocks
from dataset import Dataset
from metrics import DistanceMetric, HammingMetric, WeightedPaletteMetric, PerceptualMetric, InverseAwareMetric
from fit import fit_charset, load_pinned_glyphs, parse_glyph_grid


@dataclass
class ImageResult:
    filename: str
    pixel_error_pct: float
    perceptual_error: float


@dataclass
class RunResult:
    seed: int
    pixel_error_pct: float
    perceptual_error: float
    worst_block_pct: float
    unused_glyphs: int
    iterations: int
    seconds: float
    images: List[ImageResult] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    dataset: str
    mode: str
    algorithm: str
    metric: str
    init: str
    restarts: int
    refine: bool
    glyphs: int
    optimize: bool
    total_images: int
    total_blocks: int
    runs: List[RunResult]

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for key in ("pixel_error_pct", "perceptual_error", "worst_block_pct", "unused_glyphs", "seconds"):
            values = np.array([getattr(r, key) for r in self.runs], dtype=float)
            out[key] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        return out

    def per_image_mean(self) -> Dict[str, Dict[str, float]]:
        names = [img.filename for img in self.runs[0].images]
        out: Dict[str, Dict[str, float]] = {}
        for i, name in enumerate(names):
            out[name] = {
                "pixel_error_pct": float(np.mean([r.images[i].pixel_error_pct for r in self.runs])),
                "perceptual_error": float(np.mean([r.images[i].perceptual_error for r in self.runs])),
            }
        return out

    def to_dict(self) -> dict:
        data = asdict(self)
        data["summary"] = self.summary()
        data["per_image_mean"] = self.per_image_mean()
        return data


def _luminance_lut(colormap: Optional[Sequence[int]], palette_size: int) -> np.ndarray:
    """Maps palette indices to luminance (0..255). Falls back to an even grey ramp."""
    if colormap is None or len(colormap) < palette_size * 3:
        return np.linspace(0.0, 255.0, palette_size)
    rgb = np.asarray(colormap[: palette_size * 3], dtype=float).reshape(palette_size, 3)
    return rgb @ np.array([0.299, 0.587, 0.114])


def _box_blur3(image: np.ndarray) -> np.ndarray:
    """3x3 box blur with edge replication."""
    padded = np.pad(image, 1, mode="edge")
    h, w = image.shape
    acc = np.zeros((h, w), dtype=float)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy:dy + h, dx:dx + w]
    return acc / 9.0


def perceptual_error(original: np.ndarray, reconstructed: np.ndarray, lut: np.ndarray) -> float:
    """Mean absolute difference of blurred luminance images, on a 0..255 scale."""
    a = _box_blur3(lut[original])
    b = _box_blur3(lut[reconstructed])
    return float(np.mean(np.abs(a - b)))


def evaluate_charset(dataset: Dataset, centroids: np.ndarray, metric: DistanceMetric) -> dict:
    """
    Maps every block to its best glyph (as the trainer's metric sees it) and measures
    the reconstruction quality per image and in total.
    """
    blocks = dataset.blocks
    labels, _, reconstructed_blocks, _ = metric.reconstruct(blocks, centroids)

    block_pixels = blocks.shape[1] * blocks.shape[2]
    block_mismatch = np.sum(reconstructed_blocks != blocks, axis=(1, 2))
    lut = _luminance_lut(dataset.colormap, dataset.palette_size)

    images: List[ImageResult] = []
    total_mismatch = 0
    total_pixels = 0
    weighted_perceptual = 0.0
    offset = 0
    for img, name, shape in zip(dataset.images, dataset.filenames, dataset.image_shapes):
        h, w = shape
        n_blocks = (h // 8) * (w // dataset.block_width)
        rec = reconstruct_from_blocks(
            reconstructed_blocks[offset:offset + n_blocks], (h, w), block_width=dataset.block_width
        )
        offset += n_blocks
        mismatch = int(np.sum(rec != img))
        perc = perceptual_error(img, rec, lut)
        images.append(ImageResult(name, 100.0 * mismatch / img.size, perc))
        total_mismatch += mismatch
        total_pixels += img.size
        weighted_perceptual += perc * img.size

    used = np.bincount(labels, minlength=len(centroids))
    return {
        "pixel_error_pct": 100.0 * total_mismatch / total_pixels,
        "perceptual_error": weighted_perceptual / total_pixels,
        "worst_block_pct": 100.0 * float(block_mismatch.max()) / block_pixels,
        "unused_glyphs": int(np.sum(used == 0)),
        "images": images,
    }


def run_benchmark(
    dataset_dir: str,
    mode: str = "antic45",
    algorithm: str = "kmeans",
    glyphs: int = 128,
    max_iters: int = 100,
    seeds: Sequence[int] = (0, 1, 2),
    cost_matrix: Optional[np.ndarray] = None,
    optimize: bool = False,
    optimization_threshold: int = 0,
    max_optimization_iters: int = 10,
    pad: bool = True,
    pattern: str = "*.png",
    metric: str = "hamming",
    blur: float = 1.5,
    hamming_weight: float = 0.25,
    inverse: bool = False,
    glyph_grid=None,
    init: str = "kmeans++",
    restarts: int = 1,
    refine: bool = False,
    refine_passes: int = 5,
    pin: Optional[str] = None,
) -> BenchmarkResult:
    dataset = Dataset(dataset_dir, mode=mode, pad=pad, pattern=pattern)
    metric_name = metric
    metric: DistanceMetric
    if metric_name == "perceptual":
        metric = PerceptualMetric(
            dataset.colormap,
            dataset.palette_size,
            pixel_aspect=dataset.mode_spec.pixel_aspect,
            hamming_weight=hamming_weight,
            blur=blur,
        )
    elif cost_matrix is not None:
        metric = WeightedPaletteMetric(cost_matrix)
    else:
        metric = HammingMetric()
    if inverse:
        metric = InverseAwareMetric(metric, dataset.palette_size)

    fixed = load_pinned_glyphs(pin, mode) if pin else None
    grid = parse_glyph_grid(glyph_grid) if isinstance(glyph_grid, str) else glyph_grid
    runs: List[RunResult] = []
    for seed in seeds:
        np.random.seed(seed)
        start = time.perf_counter()
        glyph_list, iterations = fit_charset(
            dataset.blocks,
            metric,
            glyphs,
            algorithm=algorithm,
            max_iters=max_iters,
            init=init,
            restarts=restarts,
            optimize=optimize,
            optimization_threshold=optimization_threshold,
            max_optimization_iters=max_optimization_iters,
            refine=refine,
            refine_passes=refine_passes,
            fixed_glyphs=fixed,
            palette_size=dataset.palette_size,
            glyph_grid=grid,
        )
        seconds = time.perf_counter() - start
        centroids = np.array([g.bitmap for g in glyph_list], dtype=np.uint8)
        ev = evaluate_charset(dataset, centroids, metric)
        runs.append(RunResult(
            seed=int(seed),
            pixel_error_pct=ev["pixel_error_pct"],
            perceptual_error=ev["perceptual_error"],
            worst_block_pct=ev["worst_block_pct"],
            unused_glyphs=ev["unused_glyphs"],
            iterations=iterations,
            seconds=seconds,
            images=ev["images"],
        ))

    return BenchmarkResult(
        dataset=dataset_dir,
        mode=mode,
        algorithm=algorithm,
        metric=metric_name + ("+inverse" if inverse else "") + (f"+grid{grid[0]}x{grid[1]}" if grid else ""),
        init=init,
        restarts=restarts,
        refine=refine,
        glyphs=glyphs,
        optimize=optimize,
        total_images=len(dataset.images),
        total_blocks=len(dataset.blocks),
        runs=runs,
    )


def format_report(result: BenchmarkResult) -> str:
    s = result.summary()
    lines = [
        f"Benchmark: {result.dataset}",
        f"  mode={result.mode} algorithm={result.algorithm} metric={result.metric} glyphs={result.glyphs} "
        f"init={result.init} restarts={result.restarts} refine={result.refine} "
        f"optimize={result.optimize} seeds={[r.seed for r in result.runs]}",
        f"  images={result.total_images} blocks={result.total_blocks}",
        "",
        f"  {'measure':<20}{'mean':>10}{'std':>10}{'min':>10}{'max':>10}",
    ]
    for key in ("pixel_error_pct", "perceptual_error", "worst_block_pct", "unused_glyphs", "seconds"):
        v = s[key]
        lines.append(f"  {key:<20}{v['mean']:>10.3f}{v['std']:>10.3f}{v['min']:>10.3f}{v['max']:>10.3f}")
    lines += ["", f"  {'image':<32}{'pixel_err%':>12}{'perceptual':>12}"]
    for name, v in result.per_image_mean().items():
        lines.append(f"  {name:<32}{v['pixel_error_pct']:>12.3f}{v['perceptual_error']:>12.3f}")
    return "\n".join(lines)
