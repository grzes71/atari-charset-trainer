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
        if self.cost_matrix.shape != (4, 4):
            raise ValueError(f"Cost matrix must have shape (4, 4), got {self.cost_matrix.shape}")
        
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
