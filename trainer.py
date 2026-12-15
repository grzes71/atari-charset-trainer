from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import numpy as np
from glyph import Glyph
from metrics import DistanceMetric

INIT_METHODS = ("random", "kmeans++")


def check_glyph_grid(cell: Optional[Tuple[int, int]], block_shape: Tuple[int, int]) -> None:
    """Validates that a (width, height) cell tiles the (8, W) glyph exactly."""
    if cell is None:
        return
    cw, ch = cell
    h, w = block_shape
    if cw <= 0 or ch <= 0 or w % cw or h % ch:
        raise ValueError(
            f"Glyph grid {cw}x{ch} does not tile a {w}x{h} glyph: width must divide {w} and height must divide {h}."
        )


def best_pixel_colours(
    cluster_blocks: np.ndarray, cost: np.ndarray, cell: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    For each pixel position, picks the palette colour with the lowest total cost over
    all blocks in the cluster. With a 0/1 cost (Hamming) this is a per-pixel majority
    vote, which is the exact best glyph for that cluster.

    With a glyph grid (cell = (width, height)) the glyph is made of "fat pixels": every
    cell gets one colour, chosen over all pixels of the cell in all blocks.

    Args:
        cluster_blocks: (M, 8, W) palette indices.
        cost: (P, P) matrix, cost[u, v] = cost of drawing v where u is wanted.
        cell: optional (width, height) of a fat pixel.
    """
    palette_size = cost.shape[0]
    h, w = cluster_blocks.shape[1:]
    # counts[y, x, u] = how many blocks want colour u at pixel (y, x)
    counts = np.stack([(cluster_blocks == u).sum(axis=0) for u in range(palette_size)], axis=-1)
    if cell is None:
        totals = counts @ cost  # total cost of choosing v at each pixel
        return np.argmin(totals, axis=-1).astype(np.uint8)
    cw, ch = cell
    cells = counts.reshape(h // ch, ch, w // cw, cw, palette_size).sum(axis=(1, 3))
    choice = np.argmin(cells @ cost, axis=-1).astype(np.uint8)
    return np.repeat(np.repeat(choice, ch, axis=0), cw, axis=1)


def project_to_grid(glyphs: np.ndarray, cost: np.ndarray, cell: Optional[Tuple[int, int]]) -> np.ndarray:
    """Turns each glyph into the closest fat-pixel glyph (per-cell lowest cost colour)."""
    if cell is None:
        return glyphs
    return np.array([best_pixel_colours(g[np.newaxis], cost, cell) for g in glyphs], dtype=np.uint8).reshape(glyphs.shape)


class Trainer(ABC):
    def __init__(
        self,
        metric: DistanceMetric,
        max_iters: int = 100,
        init: str = "random",
        glyph_grid: Optional[Tuple[int, int]] = None,
    ):
        if init not in INIT_METHODS:
            raise ValueError(f"Unknown init method '{init}'. Available: {', '.join(INIT_METHODS)}")
        self.metric: DistanceMetric = metric
        self.max_iters: int = max_iters
        self.init: str = init
        # (width, height) of a "fat pixel"; learned glyphs are constant on each cell.
        self.glyph_grid: Optional[Tuple[int, int]] = tuple(glyph_grid) if glyph_grid else None
        self._cost: Optional[np.ndarray] = None

    def _prepare(self, blocks: np.ndarray) -> None:
        check_glyph_grid(self.glyph_grid, blocks.shape[1:])
        palette_size = max(1, int(np.max(blocks)) + 1)
        self._cost = self.metric.pixel_cost_matrix(palette_size)

    def _project(self, glyphs: np.ndarray) -> np.ndarray:
        return project_to_grid(glyphs, self._cost, self.glyph_grid)

    @abstractmethod
    def train(
        self,
        blocks: np.ndarray,
        num_glyphs: int,
        init_centroids: Optional[np.ndarray] = None,
        fixed_glyphs: Optional[np.ndarray] = None,
    ) -> Tuple[List[Glyph], np.ndarray, int]:
        """
        Trains the model to find num_glyphs representational glyphs from blocks.

        Args:
            blocks: numpy array of shape (N, 8, W)
            num_glyphs: number of glyphs to learn (including fixed ones)
            init_centroids: optional pre-initialized centroids/medoids to start from
            fixed_glyphs: optional (F, 8, W) glyphs that must stay unchanged; they
                          occupy the first F slots of the charset.

        Returns:
            A tuple of (glyphs list, labels array, iterations count)
        """
        pass

    def _initial_centroids(
        self,
        blocks: np.ndarray,
        num_glyphs: int,
        init_centroids: Optional[np.ndarray],
        fixed_glyphs: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, int]:
        """Returns (centroids, number of fixed glyphs at the front)."""
        n_fixed = 0 if fixed_glyphs is None else len(fixed_glyphs)
        if n_fixed > num_glyphs:
            raise ValueError(f"{n_fixed} pinned glyphs do not fit in a charset of {num_glyphs}.")
        if init_centroids is not None:
            if len(init_centroids) != num_glyphs:
                raise ValueError(f"Expected {num_glyphs} initial centroids, got {len(init_centroids)}.")
            centroids = init_centroids.copy()
            if n_fixed:
                centroids[:n_fixed] = fixed_glyphs
            return centroids, n_fixed

        n_free = num_glyphs - n_fixed
        start = np.asarray(fixed_glyphs, dtype=np.uint8) if n_fixed else np.empty((0,) + blocks.shape[1:], np.uint8)
        if self.init == "kmeans++":
            free = self._kmeanspp(blocks, n_free, start)
        else:
            replace = len(blocks) < n_free
            free = blocks[np.random.choice(len(blocks), n_free, replace=replace)].copy()
        if len(free):
            free = self._project(free)
        return np.concatenate([start, free]).astype(np.uint8), n_fixed

    def _kmeanspp(self, blocks: np.ndarray, count: int, existing: np.ndarray) -> np.ndarray:
        """k-means++ seeding: each new seed is picked with probability ~ distance^2 to the nearest seed so far."""
        N = len(blocks)
        chosen: List[np.ndarray] = []
        if len(existing):
            nearest = self.metric.compute_distances_batch(blocks, existing).min(axis=1)
        else:
            first = blocks[np.random.randint(N)]
            chosen.append(first)
            nearest = self.metric.compute_distances_batch(blocks, first[np.newaxis])[:, 0]
        while len(chosen) < count:
            weights = np.maximum(nearest, 0.0) ** 2
            total = weights.sum()
            idx = np.random.choice(N, p=weights / total) if total > 0 else np.random.randint(N)
            seed = blocks[idx]
            chosen.append(seed)
            nearest = np.minimum(nearest, self.metric.compute_distances_batch(blocks, seed[np.newaxis])[:, 0])
        if not chosen:
            return np.empty((0,) + blocks.shape[1:], np.uint8)
        return np.array(chosen[:count], dtype=np.uint8)

    def _create_glyphs(self, blocks: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> List[Glyph]:
        """Helper to package the trained centroids/medoids into Glyph objects."""
        glyphs = []
        num_glyphs = len(centroids)
        palette_size = max(1, int(np.max(blocks)) + 1, int(np.max(centroids)) + 1)
        for j in range(num_glyphs):
            bitmap = centroids[j]
            cluster_indices = (labels == j)
            usage_count = int(np.sum(cluster_indices))

            if usage_count > 0:
                cluster_blocks = blocks[cluster_indices]
                dists = self.metric.compute_distances_batch(cluster_blocks, bitmap[np.newaxis, :, :])[:, 0]
                total_error = float(np.sum(dists))
            else:
                total_error = 0.0

            glyphs.append(Glyph(
                bitmap=bitmap,
                palette_size=palette_size,
                usage_count=usage_count,
                total_error=total_error
            ))
        return glyphs


class KMeansTrainer(Trainer):
    """
    Lloyd's algorithm on palette images. The update step picks, for every pixel, the
    colour with the lowest total cost over the cluster (a majority vote for Hamming),
    instead of averaging palette indices, which are labels and not ordered values.
    """

    def train(self, blocks, num_glyphs, init_centroids=None, fixed_glyphs=None):
        N = len(blocks)
        if N == 0:
            raise ValueError("Training dataset contains 0 blocks.")

        self._prepare(blocks)
        cost = self._cost
        centroids, n_fixed = self._initial_centroids(blocks, num_glyphs, init_centroids, fixed_glyphs)

        labels = np.zeros(N, dtype=np.intp)
        iterations = 0

        for _ in range(self.max_iters):
            iterations += 1
            old_centroids = centroids.copy()

            dists = self.metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)

            for j in range(n_fixed, num_glyphs):
                cluster_mask = (labels == j)
                if np.any(cluster_mask):
                    members = self.metric.align(blocks[cluster_mask], centroids[j])
                    centroids[j] = best_pixel_colours(members, cost, self.glyph_grid)
                else:
                    centroids[j] = self._project(blocks[np.random.choice(N)][np.newaxis])[0]

            if np.array_equal(centroids, old_centroids):
                break

        dists = self.metric.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        glyphs = self._create_glyphs(blocks, centroids, labels)
        return glyphs, labels, iterations


class KMedoidsTrainer(Trainer):
    def train(self, blocks, num_glyphs, init_centroids=None, fixed_glyphs=None):
        N = len(blocks)
        if N == 0:
            raise ValueError("Training dataset contains 0 blocks.")

        self._prepare(blocks)
        centroids, n_fixed = self._initial_centroids(blocks, num_glyphs, init_centroids, fixed_glyphs)

        labels = np.zeros(N, dtype=np.intp)
        iterations = 0

        for _ in range(self.max_iters):
            iterations += 1
            old_centroids = centroids.copy()

            dists = self.metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)

            for j in range(n_fixed, num_glyphs):
                cluster_mask = (labels == j)
                if np.any(cluster_mask):
                    cluster_blocks = self.metric.align(blocks[cluster_mask], centroids[j])
                    # Sub-sample candidates on big clusters to bound time and memory.
                    if len(cluster_blocks) > 200:
                        candidate_indices = np.random.choice(len(cluster_blocks), 200, replace=False)
                        candidates = cluster_blocks[candidate_indices]
                        pair_dists = self.metric.compute_distances_batch(candidates, cluster_blocks)
                        best_idx = candidate_indices[np.argmin(np.sum(pair_dists, axis=1))]
                    else:
                        pair_dists = self.metric.compute_distances_batch(cluster_blocks, cluster_blocks)
                        best_idx = np.argmin(np.sum(pair_dists, axis=1))
                    # With a glyph grid the medoid is snapped to the nearest fat-pixel glyph.
                    centroids[j] = self._project(cluster_blocks[best_idx][np.newaxis])[0]
                else:
                    centroids[j] = self._project(blocks[np.random.choice(N)][np.newaxis])[0]

            if np.array_equal(centroids, old_centroids):
                break

        dists = self.metric.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        glyphs = self._create_glyphs(blocks, centroids, labels)
        return glyphs, labels, iterations
