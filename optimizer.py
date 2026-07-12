from typing import List, Tuple
import numpy as np
from glyph import Glyph
from trainer import Trainer

def optimize_charset(
    blocks: np.ndarray,
    glyphs: List[Glyph],
    trainer: Trainer,
    threshold: int = 0,
    max_optimization_iters: int = 10,
) -> Tuple[List[Glyph], np.ndarray]:
    """
    Optimizes the learned charset by replacing weak glyphs with poorly reconstructed blocks,
    and then refines the model using the trainer.
    
    Args:
        blocks: A numpy array of shape (N, 8, 4) containing all dataset blocks.
        glyphs: The current list of Glyph objects.
        trainer: The Trainer instance to run refinement steps.
        threshold: The usage count threshold below or equal to which a glyph is considered 'weak'.
        max_optimization_iters: The maximum number of optimization loops.
        
    Returns:
        A tuple of (optimized glyphs list, labels array).
    """
    N = len(blocks)
    num_glyphs = len(glyphs)
    if N == 0 or num_glyphs == 0:
        return glyphs, np.zeros(N, dtype=np.intp)
        
    current_glyphs = list(glyphs)
    current_labels = np.zeros(N, dtype=np.intp)
    
    for opt_iter in range(max_optimization_iters):
        # 1. Identify weak glyphs (usage_count <= threshold)
        weak_indices = [i for i, g in enumerate(current_glyphs) if g.usage_count <= threshold]
        if not weak_indices:
            # Convergence: no weak glyphs to replace
            break
            
        # 2. Extract bitmaps from current glyphs
        centroids = np.array([g.bitmap for g in current_glyphs], dtype=np.uint8)
        
        # 3. Calculate distance from every block to every centroid to find best matches and errors
        dists = trainer.metric.compute_distances_batch(blocks, centroids)
        current_labels = np.argmin(dists, axis=1)
        errors = dists[np.arange(N), current_labels]
        
        # 4. Find poorest reconstructed blocks
        # Sort block indices descending by reconstruction error
        sorted_block_indices = np.argsort(errors)[::-1]
        
        # Track unique bitmaps to avoid replacing weak glyphs with duplicate patterns
        centroids_flat = {b.tobytes() for b in centroids}
        replacement_blocks = []
        
        for idx in sorted_block_indices:
            candidate = blocks[idx]
            cand_bytes = candidate.tobytes()
            # Ensure candidate is not already in the charset and not selected twice
            if cand_bytes not in centroids_flat:
                replacement_blocks.append(candidate)
                centroids_flat.add(cand_bytes)
                if len(replacement_blocks) == len(weak_indices):
                    break
                    
        # Fallback if we couldn't find enough unique brand new blocks
        if len(replacement_blocks) < len(weak_indices):
            for idx in sorted_block_indices:
                candidate = blocks[idx]
                if len(replacement_blocks) == len(weak_indices):
                    break
                # Ensure no duplicate patterns within replacement_blocks
                if not any(np.array_equal(candidate, r) for r in replacement_blocks):
                    replacement_blocks.append(candidate)
                    
        # If we still can't find replacement blocks, stop the optimization
        if not replacement_blocks:
            break
            
        # 5. Replace weak glyphs with the selected poor blocks
        for weak_idx, rep_block in zip(weak_indices, replacement_blocks):
            centroids[weak_idx] = rep_block
            
        # 6. Re-run training (refinement) using the new centroids
        current_glyphs, current_labels, _ = trainer.train(blocks, num_glyphs, init_centroids=centroids)
        
    return current_glyphs, current_labels
