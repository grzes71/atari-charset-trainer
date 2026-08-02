import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class Glyph:
    bitmap: np.ndarray       # shape (8, W) with palette indices
    palette_size: int = 4
    histogram: np.ndarray = None  # type: ignore
    edge_map: np.ndarray = None   # type: ignore
    complexity: float = None      # type: ignore
    usage_count: int = 0
    total_error: float = 0.0

    def __post_init__(self) -> None:
        if self.palette_size <= 0:
            raise ValueError(f"Palette size must be positive, got {self.palette_size}")

        # Validate bitmap shape and values
        if self.bitmap.ndim != 2:
            raise ValueError(f"Glyph bitmap must be a 2D array, got {self.bitmap.ndim} dimensions")

        h, w = self.bitmap.shape
        if h != 8 or w <= 0:
            raise ValueError(f"Glyph bitmap must have shape (8, W) with W > 0, got {self.bitmap.shape}")
        
        # Ensure array contains valid indices 0..(palette_size-1)
        valid_values = np.arange(self.palette_size, dtype=np.uint8)
        if not np.isin(self.bitmap, valid_values).all():
            raise ValueError(
                f"Glyph bitmap contains invalid palette indices. All pixels must be in 0..{self.palette_size - 1}."
            )
        
        # Ensure correct type
        if self.bitmap.dtype != np.uint8:
            self.bitmap = self.bitmap.astype(np.uint8)

        # Calculate histogram of values 0..(palette_size-1) if not provided
        if self.histogram is None:
            self.histogram = np.bincount(self.bitmap.ravel(), minlength=self.palette_size)
        else:
            if self.histogram.shape != (self.palette_size,):
                raise ValueError(
                    f"Histogram must have shape ({self.palette_size},), got {self.histogram.shape}"
                )
            self.histogram = np.asarray(self.histogram, dtype=np.int64)

        # Calculate complexity if not provided
        if self.complexity is None:
            h_transitions = np.sum(self.bitmap[:, :-1] != self.bitmap[:, 1:])
            v_transitions = np.sum(self.bitmap[:-1, :] != self.bitmap[1:, :])
            self.complexity = float(h_transitions + v_transitions)
        else:
            self.complexity = float(self.complexity)

        # Calculate edge map if not provided
        if self.edge_map is None:
            self.edge_map = np.zeros_like(self.bitmap, dtype=np.uint8)
            for y in range(h):
                for x in range(w):
                    is_edge = False
                    val = self.bitmap[y, x]
                    # Check 4-connectivity neighbors
                    if y > 0 and self.bitmap[y - 1, x] != val:
                        is_edge = True
                    elif y < h - 1 and self.bitmap[y + 1, x] != val:
                        is_edge = True
                    elif x > 0 and self.bitmap[y, x - 1] != val:
                        is_edge = True
                    elif x < w - 1 and self.bitmap[y, x + 1] != val:
                        is_edge = True
                    if is_edge:
                        self.edge_map[y, x] = 1
        else:
            if self.edge_map.shape != self.bitmap.shape:
                raise ValueError(f"Edge map must have shape {self.bitmap.shape}, got {self.edge_map.shape}")
            self.edge_map = np.asarray(self.edge_map, dtype=np.uint8)
