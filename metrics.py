from abc import ABC, abstractmethod
import numpy as np

class DistanceMetric(ABC):
    @abstractmethod
    def compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Computes the distance between two 8x4 blocks.
        
        Args:
            a: A numpy array of shape (8, 4)
            b: A numpy array of shape (8, 4)
            
        Returns:
            A float representing the distance.
        """
        pass

    @abstractmethod
    def compute_distances_batch(self, blocks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Computes distances between a batch of blocks and a set of centroids/glyphs.
        
        Args:
            blocks: A numpy array of shape (N, 8, 4)
            centroids: A numpy array of shape (K, 8, 4)
            
        Returns:
            A numpy array of shape (N, K) containing distances, where element [i, j]
            is the distance between blocks[i] and centroids[j].
        """
        pass

    def pixel_cost_matrix(self, palette_size: int) -> np.ndarray:
        """
        Cost of drawing colour v where colour u is wanted, per single pixel (P x P).
        Used to pick the best colour for each glyph pixel. For metrics that are a plain
        sum over pixels this is exact; for others it is an approximation.
        """
        return 1.0 - np.eye(palette_size)

    def config(self) -> dict:
        """Serializable description of the metric, stored in charset.model."""
        return {"type": "hamming"}

    def align(self, blocks: np.ndarray, glyph: np.ndarray) -> np.ndarray:
        """
        Returns the blocks as the glyph actually reproduces them. For plain metrics this is
        the blocks unchanged; InverseAwareMetric flips blocks that match the glyph's inverse.
        """
        return blocks

    def reconstruct(self, blocks: np.ndarray, centroids: np.ndarray):
        """
        Maps every block to its best glyph.

        Returns (labels, inverted, reconstructed_blocks, errors), where `inverted` marks blocks
        drawn with the inverse-video variant of their glyph (always False here).
        """
        dists = self.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        errors = dists[np.arange(len(blocks)), labels]
        inverted = np.zeros(len(blocks), dtype=bool)
        return labels, inverted, centroids[labels], errors

class HammingMetric(DistanceMetric):
    def compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a != b))

    def compute_distances_batch(self, blocks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        # Broad-casted inequality comparison: shape (N, 1, 8, 4) vs (1, K, 8, 4)
        diff = blocks[:, np.newaxis, :, :] != centroids[np.newaxis, :, :, :]
        return np.sum(diff, axis=(2, 3)).astype(float)

class WeightedPaletteMetric(DistanceMetric):
    def __init__(self, cost_matrix: np.ndarray):
        self.cost_matrix: np.ndarray = np.asarray(cost_matrix, dtype=float)
        if self.cost_matrix.ndim != 2 or self.cost_matrix.shape[0] != self.cost_matrix.shape[1]:
            raise ValueError(
                f"Cost matrix must be a square 2D matrix, got shape {self.cost_matrix.shape}"
            )
        
    def pixel_cost_matrix(self, palette_size: int) -> np.ndarray:
        return self.cost_matrix[:palette_size, :palette_size]

    def config(self) -> dict:
        return {"type": "weighted_palette"}

    def compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        # Cast to integer for safe indexing
        a_idx = np.asarray(a, dtype=np.intp)
        b_idx = np.asarray(b, dtype=np.intp)
        return float(np.sum(self.cost_matrix[a_idx, b_idx]))

    def compute_distances_batch(self, blocks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        # Cast to integer arrays for advanced indexing
        u = np.asarray(blocks[:, np.newaxis, :, :], dtype=np.intp)
        v = np.asarray(centroids[np.newaxis, :, :, :], dtype=np.intp)
        # Vectorized lookup in cost matrix
        lookup = self.cost_matrix[u, v]
        return np.sum(lookup, axis=(2, 3))


class PerceptualMetric(DistanceMetric):
    """
    Compares how blocks *look* rather than which exact pixels match.

    Each block is converted to RGB using the dataset palette, softly blurred with a
    3-tap binomial filter inside the block, and blocks are compared with the mean
    absolute colour difference (scaled to 0..1 per pixel). This makes a slightly
    shifted dither pattern much cheaper than losing the pattern entirely, and makes
    a swap between two similar colours cheaper than one between black and white.

    An optional Hamming term (hamming_weight * number of differing pixels) keeps
    exact detail from being ignored completely.

    Args:
        colormap: flat RGB palette (r0, g0, b0, r1, ...) with at least palette_size entries.
        palette_size: number of colours in the mode.
        pixel_aspect: on-screen width/height ratio of one pixel (2.0 for ANTIC 4/5,
                      whose pixels are twice as wide as tall). Wider pixels mean the
                      horizontal neighbour is further away and is blurred in less.
        hamming_weight: weight of the exact pixel-mismatch term.
        blur: Gaussian blur sigma in on-screen pixels (pixel height units); 0 disables blur.
    """

    def __init__(
        self,
        colormap,
        palette_size: int,
        pixel_aspect: float = 1.0,
        hamming_weight: float = 0.25,
        blur: float = 1.5,
    ):
        if colormap is None or len(colormap) < palette_size * 3:
            # Fallback: evenly spaced greys
            grey = np.linspace(0.0, 255.0, palette_size)
            rgb = np.stack([grey, grey, grey], axis=1)
        else:
            rgb = np.asarray(colormap[: palette_size * 3], dtype=float).reshape(palette_size, 3)
        self.colormap = [int(v) for v in rgb.flatten()]
        self.palette_size = int(palette_size)
        self.pixel_aspect = float(pixel_aspect)
        self.hamming_weight = float(hamming_weight)
        self.blur = float(blur)
        self._rgb = (rgb / 255.0).astype(np.float32)
        self._kernel_v = self._gaussian_kernel(self.blur, 1.0)
        self._kernel_h = self._gaussian_kernel(self.blur, self.pixel_aspect)

    def pixel_cost_matrix(self, palette_size: int) -> np.ndarray:
        rgb = self._rgb[:palette_size]
        colour = np.abs(rgb[:, None, :] - rgb[None, :, :]).mean(axis=2)
        return colour + self.hamming_weight * (1.0 - np.eye(palette_size))

    def config(self) -> dict:
        return {
            "type": "perceptual",
            "pixel_aspect": self.pixel_aspect,
            "hamming_weight": self.hamming_weight,
            "blur": self.blur,
        }

    @staticmethod
    def _gaussian_kernel(sigma: float, step: float, radius: int = 2) -> np.ndarray:
        """Gaussian weights for neighbours that sit `step` screen pixels apart."""
        if sigma <= 0:
            k = np.zeros(2 * radius + 1, dtype=np.float32)
            k[radius] = 1.0
            return k
        d = np.arange(-radius, radius + 1, dtype=np.float32) * step
        k = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
        return (k / k.sum()).astype(np.float32)

    @staticmethod
    def _blur_axis(x: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
        n = x.shape[axis]
        idx = np.arange(n)
        radius = len(kernel) // 2
        out = np.zeros_like(x)
        for i, w in enumerate(kernel):
            if w == 0:
                continue
            shifted = np.take(x, np.clip(idx + i - radius, 0, n - 1), axis=axis)
            out += w * shifted
        return out

    def transform(self, blocks: np.ndarray) -> np.ndarray:
        """(N, 8, W) palette indices -> (N, 8*W*3) blurred RGB features."""
        blocks = np.asarray(blocks, dtype=np.intp)
        rgb = self._rgb[blocks]  # (N, 8, W, 3)
        rgb = self._blur_axis(rgb, self._kernel_v, axis=1)
        rgb = self._blur_axis(rgb, self._kernel_h, axis=2)
        return rgb.reshape(len(blocks), -1)

    def compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(self.compute_distances_batch(a[np.newaxis], b[np.newaxis])[0, 0])

    def compute_distances_batch(self, blocks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        fa = self.transform(blocks)
        fb = self.transform(centroids)
        n, k = len(fa), len(fb)
        out = np.empty((n, k), dtype=float)
        # Chunk to keep the (chunk, K, D) temporary around 32 MB.
        chunk = max(1, int(8_000_000 // max(1, k * fa.shape[1])))
        for s in range(0, n, chunk):
            diff = np.abs(fa[s:s + chunk, np.newaxis, :] - fb[np.newaxis, :, :])
            # mean over the 3 channels -> per-pixel colour difference in 0..1
            out[s:s + chunk] = diff.sum(axis=2) / 3.0
        if self.hamming_weight:
            out += self.hamming_weight * HammingMetric().compute_distances_batch(blocks, centroids)
        return out


class InverseAwareMetric(DistanceMetric):
    """
    Wraps a 2-colour metric so that every glyph can also be drawn in inverse video.

    On ANTIC 2 (GR.0) screen codes 128..255 show glyph (code - 128) with pixels inverted
    (with CHACTL bit 1 set, the OS default). A block therefore matches a glyph if it is
    close to the glyph *or* to its negative, which effectively doubles the number of shapes
    a 128-glyph charset can show. For example a solid block and an empty block need only
    one glyph.
    """

    def __init__(self, base: DistanceMetric, palette_size: int = 2):
        if palette_size != 2:
            raise ValueError("Inverse video is only available in 2-colour (ANTIC 2) mode.")
        self.base = base
        self.palette_size = palette_size

    @staticmethod
    def invert(blocks: np.ndarray) -> np.ndarray:
        return (1 - np.asarray(blocks, dtype=np.uint8)).astype(np.uint8)

    def _both(self, blocks, centroids):
        normal = self.base.compute_distances_batch(blocks, centroids)
        inverse = self.base.compute_distances_batch(blocks, self.invert(centroids))
        return normal, inverse

    def compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(self.compute_distances_batch(a[np.newaxis], b[np.newaxis])[0, 0])

    def compute_distances_batch(self, blocks: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        normal, inverse = self._both(blocks, centroids)
        return np.minimum(normal, inverse)

    def pixel_cost_matrix(self, palette_size: int) -> np.ndarray:
        return self.base.pixel_cost_matrix(palette_size)

    def config(self) -> dict:
        cfg = dict(self.base.config())
        cfg["inverse"] = True
        return cfg

    def align(self, blocks: np.ndarray, glyph: np.ndarray) -> np.ndarray:
        if len(blocks) == 0:
            return blocks
        normal, inverse = self._both(blocks, glyph[np.newaxis])
        flip = inverse[:, 0] < normal[:, 0]
        out = blocks.copy()
        out[flip] = self.invert(blocks[flip])
        return out

    def reconstruct(self, blocks: np.ndarray, centroids: np.ndarray):
        normal, inverse = self._both(blocks, centroids)
        rows = np.arange(len(blocks))
        best_n = np.argmin(normal, axis=1)
        best_i = np.argmin(inverse, axis=1)
        err_n = normal[rows, best_n]
        err_i = inverse[rows, best_i]
        inverted = err_i < err_n
        labels = np.where(inverted, best_i, best_n).astype(np.intp)
        recon = centroids[labels].copy()
        recon[inverted] = self.invert(recon[inverted])
        return labels, inverted, recon, np.minimum(err_n, err_i)


def metric_from_config(config, colormap, palette_size: int, cost_matrix=None) -> DistanceMetric:
    """Rebuilds a metric from its saved configuration (see DistanceMetric.config)."""
    if config and config.get("inverse"):
        base_cfg = {k: v for k, v in config.items() if k != "inverse"}
        return InverseAwareMetric(metric_from_config(base_cfg, colormap, palette_size, cost_matrix), palette_size)
    if config and config.get("type") == "perceptual":
        return PerceptualMetric(
            colormap,
            palette_size,
            pixel_aspect=config.get("pixel_aspect", 1.0),
            hamming_weight=config.get("hamming_weight", 0.25),
            blur=config.get("blur", 1.5),
        )
    if cost_matrix is not None:
        return WeightedPaletteMetric(np.asarray(cost_matrix, dtype=float))
    return HammingMetric()
