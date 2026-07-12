import os
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
from blocks import split_to_blocks

class Dataset:
    def __init__(self, directory_path: str):
        self.directory_path: str = directory_path
        self.images: List[np.ndarray] = []
        self.filenames: List[str] = []
        self.colormap: Optional[Tuple[int, ...]] = None
        self.image_shapes: List[Tuple[int, int]] = []
        self.blocks: np.ndarray = np.empty((0, 8, 4), dtype=np.uint8)
        
        self._load_dataset()

    def _load_dataset(self) -> None:
        if not os.path.isdir(self.directory_path):
            raise FileNotFoundError(f"Directory not found: {self.directory_path}")
            
        files = sorted([f for f in os.listdir(self.directory_path) if f.lower().endswith('.png')])
        if not files:
            raise ValueError(f"No PNG files found in directory: {self.directory_path}")
            
        all_blocks = []
        for file in files:
            file_path = os.path.join(self.directory_path, file)
            with Image.open(file_path) as img:
                # 1. Validate mode "P"
                if img.mode != "P":
                    raise ValueError(f"Image {file} is not an indexed PNG (mode 'P'). Got mode '{img.mode}'.")
                
                # 2. Check dimensions (width multiple of 4, height multiple of 8)
                w, h = img.size
                if w % 4 != 0 or h % 8 != 0:
                    raise ValueError(
                        f"Invalid image size. Width must be multiple of 4. Height must be multiple of 8. (Image {file} has size {w}x{h})"
                    )
                
                # 3. Check pixel values (must be 0, 1, 2, 3)
                img_data = np.array(img)
                if not np.isin(img_data, [0, 1, 2, 3]).all():
                    raise ValueError(f"Image {file} contains pixel values outside 0..3 range.")
                
                # 4. Check palette consistency
                palette = img.getpalette()
                if palette is None or len(palette) < 12:
                    raise ValueError(f"Image {file} does not have a valid palette.")
                
                current_colormap = tuple(palette[:12])
                if self.colormap is None:
                    self.colormap = current_colormap
                else:
                    if self.colormap != current_colormap:
                        raise ValueError(
                            "Palette mismatch detected in input images. All images must share the exact same colormap."
                        )
                
                # Store data
                self.images.append(img_data)
                self.filenames.append(file)
                self.image_shapes.append((h, w))
                
                # Split to blocks
                img_blocks = split_to_blocks(img_data)
                all_blocks.append(img_blocks)
                
        if all_blocks:
            self.blocks = np.vstack(all_blocks)
