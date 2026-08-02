import numpy as np

def split_to_blocks(image: np.ndarray, block_width: int = 4) -> np.ndarray:
    """
    Splits a 2D image of shape (H, W) into Wx8 blocks.
    
    Args:
        image: A numpy array of shape (H, W)
        
        block_width: Number of pixels per glyph row.

    Returns:
        A numpy array of shape (N, 8, block_width) where N = (H/8) * (W/block_width)
    """
    if block_width <= 0:
        raise ValueError(f"Block width must be a positive integer, got {block_width}.")

    H, W = image.shape
    if H % 8 != 0 or W % block_width != 0:
        raise ValueError(
            f"Image dimensions ({H}x{W}) must be multiples of 8 (height) and {block_width} (width)."
        )
    
    H_blocks = H // 8
    W_blocks = W // block_width
    
    # Reshape and transpose to isolate the blocks
    reshaped = image.reshape(H_blocks, 8, W_blocks, block_width)
    transposed = reshaped.transpose(0, 2, 1, 3)
    blocks = transposed.reshape(-1, 8, block_width)
    
    return np.ascontiguousarray(blocks, dtype=np.uint8)

def reconstruct_from_blocks(blocks: np.ndarray, shape: tuple[int, int], block_width: int = 4) -> np.ndarray:
    """
    Reconstructs a 2D image of the given shape from a series of Wx8 blocks.
    
    Args:
        blocks: A numpy array of shape (N, 8, block_width)
        shape: A tuple (H, W) indicating the target image dimensions
        block_width: Number of pixels per glyph row.
        
    Returns:
        A 2D numpy array of shape (H, W)
    """
    if block_width <= 0:
        raise ValueError(f"Block width must be a positive integer, got {block_width}.")

    H, W = shape
    if H % 8 != 0 or W % block_width != 0:
        raise ValueError(
            f"Target dimensions ({H}x{W}) must be multiples of 8 (height) and {block_width} (width)."
        )
    
    H_blocks = H // 8
    W_blocks = W // block_width
    expected_blocks = H_blocks * W_blocks
    
    if len(blocks) != expected_blocks:
        raise ValueError(f"Expected {expected_blocks} blocks for shape {shape}, got {len(blocks)}")

    if blocks.ndim != 3 or blocks.shape[1] != 8 or blocks.shape[2] != block_width:
        raise ValueError(
            f"Blocks must have shape (N, 8, {block_width}), got {blocks.shape}"
        )
        
    # Invert the reshaping and transposing done in split_to_blocks
    reshaped = blocks.reshape(H_blocks, W_blocks, 8, block_width)
    transposed = reshaped.transpose(0, 2, 1, 3)
    image = transposed.reshape(H, W)
    
    return np.ascontiguousarray(image, dtype=np.uint8)
