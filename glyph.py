import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class Glyph:
    bitmap: np.ndarray       # shape (8, 4) with palette indices (0..3)
    histogram: np.ndarray = None  # type: ignore
    edge_map: np.ndarray = None   # type: ignore
    complexity: float = None      # type: ignore
    usage_count: int = 0
    total_error: float = 0.0

    def __post_init__(self) -> None:
        # Validate bitmap shape and values
        if self.bitmap.shape != (8, 4):
            raise ValueError(f"Glyph bitmap must have shape (8, 4), got {self.bitmap.shape}")
        
        # Ensure array contains valid indices 0..3
        if not np.isin(self.bitmap, [0, 1, 2, 3]).all():
            raise ValueError("Glyph bitmap contains invalid palette indices. All pixels must be in 0..3.")
        
        # Ensure correct type
        if self.bitmap.dtype != np.uint8:
            self.bitmap = self.bitmap.astype(np.uint8)

        # Calculate histogram of values 0..3 if not provided
        if self.histogram is None:
            self.histogram = np.bincount(self.bitmap.ravel(), minlength=4)
        else:
            if self.histogram.shape != (4,):
                raise ValueError(f"Histogram must have shape (4,), got {self.histogram.shape}")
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
            for y in range(8):
                for x in range(4):
                    is_edge = False
                    val = self.bitmap[y, x]
                    # Check 4-connectivity neighbors
                    if y > 0 and self.bitmap[y - 1, x] != val:
                        is_edge = True
                    elif y < 7 and self.bitmap[y + 1, x] != val:
                        is_edge = True
                    elif x > 0 and self.bitmap[y, x - 1] != val:
                        is_edge = True
                    elif x < 3 and self.bitmap[y, x + 1] != val:
                        is_edge = True
                    if is_edge:
                        self.edge_map[y, x] = 1
        else:
            if self.edge_map.shape != (8, 4):
                raise ValueError(f"Edge map must have shape (8, 4), got {self.edge_map.shape}")
            self.edge_map = np.asarray(self.edge_map, dtype=np.uint8)
