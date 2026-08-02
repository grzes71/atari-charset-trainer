from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import numpy as np
from glyph import Glyph
from metrics import DistanceMetric

class Trainer(ABC):
    def __init__(self, metric: DistanceMetric, max_iters: int = 100):
        self.metric: DistanceMetric = metric
        self.max_iters: int = max_iters

    @abstractmethod
    def train(self, blocks: np.ndarray, num_glyphs: int, init_centroids: Optional[np.ndarray] = None) -> Tuple[List[Glyph], np.ndarray, int]:
        """
        Trains the model to find num_glyphs representational glyphs from blocks.
        
        Args:
            blocks: numpy array of shape (N, 8, 4)
            num_glyphs: number of glyphs to learn
            init_centroids: optional pre-initialized centroids/medoids to start from
            
        Returns:
            A tuple of (glyphs list, labels array, iterations count)
        """
        pass

    def _create_glyphs(self, blocks: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> List[Glyph]:
        """Helper to package the trained centroids/medoids into Glyph objects."""
        glyphs = []
        num_glyphs = len(centroids)
        palette_size = max(1, int(np.max(blocks)) + 1)
        for j in range(num_glyphs):
            bitmap = centroids[j]
            cluster_indices = (labels == j)
            usage_count = int(np.sum(cluster_indices))
            
            if usage_count > 0:
                cluster_blocks = blocks[cluster_indices]
                # Compute distance of each block in cluster to this centroid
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
    def train(self, blocks: np.ndarray, num_glyphs: int, init_centroids: Optional[np.ndarray] = None) -> Tuple[List[Glyph], np.ndarray, int]:
        N = len(blocks)
        if N == 0:
            raise ValueError("Training dataset contains 0 blocks.")

        palette_size = max(1, int(np.max(blocks)) + 1)
            
        # 1. Initialize centroids
        if init_centroids is not None:
            if len(init_centroids) != num_glyphs:
                raise ValueError(f"Expected {num_glyphs} initial centroids, got {len(init_centroids)}.")
            centroids = init_centroids.copy()
        else:
            # Avoid duplicate selections if possible
            if N >= num_glyphs:
                init_indices = np.random.choice(N, num_glyphs, replace=False)
            else:
                init_indices = np.random.choice(N, num_glyphs, replace=True)
            centroids = blocks[init_indices].copy()
        
        labels = np.zeros(N, dtype=np.intp)
        iterations = 0
        
        for iteration in range(self.max_iters):
            iterations += 1
            old_centroids = centroids.copy()
            
            # Assignment step
            dists = self.metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)
            
            # Update step
            for j in range(num_glyphs):
                cluster_mask = (labels == j)
                if np.sum(cluster_mask) > 0:
                    cluster_blocks = blocks[cluster_mask]
                    # Compute mean as float
                    mean_block = np.mean(cluster_blocks, axis=0)
                    # Quantize to closest palette index allowed by current dataset mode.
                    centroids[j] = np.clip(np.round(mean_block), 0, palette_size - 1).astype(np.uint8)
                else:
                    # Re-initialize empty cluster with a random block from the dataset
                    centroids[j] = blocks[np.random.choice(N)]
            
            # Check convergence
            if np.array_equal(centroids, old_centroids):
                break
                
        # Final assignment to get correct labels for the final centroids
        dists = self.metric.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        
        glyphs = self._create_glyphs(blocks, centroids, labels)
        return glyphs, labels, iterations

class KMedoidsTrainer(Trainer):
    def train(self, blocks: np.ndarray, num_glyphs: int, init_centroids: Optional[np.ndarray] = None) -> Tuple[List[Glyph], np.ndarray, int]:
        N = len(blocks)
        if N == 0:
            raise ValueError("Training dataset contains 0 blocks.")
            
        # 1. Initialize medoids
        if init_centroids is not None:
            if len(init_centroids) != num_glyphs:
                raise ValueError(f"Expected {num_glyphs} initial medoids, got {len(init_centroids)}.")
            centroids = init_centroids.copy()
        else:
            if N >= num_glyphs:
                init_indices = np.random.choice(N, num_glyphs, replace=False)
            else:
                init_indices = np.random.choice(N, num_glyphs, replace=True)
            centroids = blocks[init_indices].copy()
        
        labels = np.zeros(N, dtype=np.intp)
        iterations = 0
        
        for iteration in range(self.max_iters):
            iterations += 1
            old_centroids = centroids.copy()
            
            # Assignment step
            dists = self.metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)
            
            # Update step: find medoid for each cluster
            for j in range(num_glyphs):
                cluster_mask = (labels == j)
                if np.sum(cluster_mask) > 0:
                    cluster_blocks = blocks[cluster_mask]
                    
                    # To avoid out-of-memory or slow executions on huge clusters:
                    # Sub-sample candidates if cluster size is > 200
                    if len(cluster_blocks) > 200:
                        candidate_indices = np.random.choice(len(cluster_blocks), 200, replace=False)
                        candidates = cluster_blocks[candidate_indices]
                        # Compute distances from 200 candidates to all cluster blocks
                        pair_dists = self.metric.compute_distances_batch(candidates, cluster_blocks)
                        sum_dists = np.sum(pair_dists, axis=1)
                        best_idx = candidate_indices[np.argmin(sum_dists)]
                    else:
                        # Compute full pairwise distances in cluster
                        pair_dists = self.metric.compute_distances_batch(cluster_blocks, cluster_blocks)
                        sum_dists = np.sum(pair_dists, axis=1)
                        best_idx = np.argmin(sum_dists)
                        
                    centroids[j] = cluster_blocks[best_idx]
                else:
                    # Re-initialize empty cluster with a random block from the dataset
                    centroids[j] = blocks[np.random.choice(N)]
                    
            # Check convergence
            if np.array_equal(centroids, old_centroids):
                break
                
        # Final assignment to get correct labels for the final centroids
        dists = self.metric.compute_distances_batch(blocks, centroids)
        labels = np.argmin(dists, axis=1)
        
        glyphs = self._create_glyphs(blocks, centroids, labels)
        return glyphs, labels, iterations
