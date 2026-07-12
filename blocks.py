import numpy as np

def split_to_blocks(image: np.ndarray) -> np.ndarray:
    """
    Splits a 2D image of shape (H, W) into 4x8 blocks.
    
    Args:
        image: A numpy array of shape (H, W)
        
    Returns:
        A numpy array of shape (N, 8, 4) where N = (H/8) * (W/4)
    """
    H, W = image.shape
    if H % 8 != 0 or W % 4 != 0:
        raise ValueError(f"Image dimensions ({H}x{W}) must be multiples of 8 (height) and 4 (width).")
    
    H_blocks = H // 8
    W_blocks = W // 4
    
    # Reshape and transpose to isolate the blocks
    reshaped = image.reshape(H_blocks, 8, W_blocks, 4)
    transposed = reshaped.transpose(0, 2, 1, 3)
    blocks = transposed.reshape(-1, 8, 4)
    
    return np.ascontiguousarray(blocks, dtype=np.uint8)

def reconstruct_from_blocks(blocks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    Reconstructs a 2D image of the given shape from a series of 4x8 blocks.
    
    Args:
        blocks: A numpy array of shape (N, 8, 4)
        shape: A tuple (H, W) indicating the target image dimensions
        
    Returns:
        A 2D numpy array of shape (H, W)
    """
    H, W = shape
    if H % 8 != 0 or W % 4 != 0:
        raise ValueError(f"Target dimensions ({H}x{W}) must be multiples of 8 (height) and 4 (width).")
    
    H_blocks = H // 8
    W_blocks = W // 4
    expected_blocks = H_blocks * W_blocks
    
    if len(blocks) != expected_blocks:
        raise ValueError(f"Expected {expected_blocks} blocks for shape {shape}, got {len(blocks)}")
        
    # Invert the reshaping and transposing done in split_to_blocks
    reshaped = blocks.reshape(H_blocks, W_blocks, 8, 4)
    transposed = reshaped.transpose(0, 2, 1, 3)
    image = transposed.reshape(H, W)
    
    return np.ascontiguousarray(image, dtype=np.uint8)
