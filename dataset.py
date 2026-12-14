import os
import copy
import fnmatch
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
from blocks import split_to_blocks
from video_mode import get_mode_spec

class Dataset:
    def __init__(self, directory_path: str, mode: str = "antic45", pad: bool = False, pattern: str = "*.png"):
        """
        Args:
            directory_path: Directory with indexed PNG files.
            mode: Target video mode name.
            pad: If True, images whose size is not a multiple of the block size are
                 padded at the bottom/right with palette index 0 instead of rejected.
            pattern: Filename glob (case-insensitive) selecting which PNG files to load.
        """
        self.pattern: str = pattern
        self.directory_path: str = directory_path
        self.pad: bool = pad
        self.mode: str = mode
        self.mode_spec = get_mode_spec(mode)
        self.block_width: int = self.mode_spec.block_width
        self.palette_size: int = self.mode_spec.palette_size
        self.images: List[np.ndarray] = []
        self.filenames: List[str] = []
        self.colormap: Optional[Tuple[int, ...]] = None
        self.image_shapes: List[Tuple[int, int]] = []
        self.blocks: np.ndarray = np.empty((0, 8, self.block_width), dtype=np.uint8)
        
        self._load_dataset()

    def _load_dataset(self) -> None:
        if not os.path.isdir(self.directory_path):
            raise FileNotFoundError(f"Directory not found: {self.directory_path}")
            
        files = sorted([
            f for f in os.listdir(self.directory_path)
            if f.lower().endswith('.png') and fnmatch.fnmatch(f.lower(), self.pattern.lower())
        ])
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
                if self.pad:
                    w = -(-w // self.block_width) * self.block_width
                    h = -(-h // 8) * 8
                elif w % self.block_width != 0 or h % 8 != 0:
                    raise ValueError(
                        f"Invalid image size. Width must be multiple of {self.block_width}. Height must be multiple of 8. (Image {file} has size {w}x{h})"
                    )
                
                # 3. Check pixel values (must match current mode palette range)
                img_data = np.array(img)
                valid_values = np.arange(self.palette_size, dtype=np.uint8)
                if not np.isin(img_data, valid_values).all():
                    raise ValueError(f"Image {file} contains pixel values outside 0..{self.palette_size - 1} range.")
                if img_data.shape != (h, w):
                    padded = np.zeros((h, w), dtype=np.uint8)
                    padded[:img_data.shape[0], :img_data.shape[1]] = img_data
                    img_data = padded
                
                # 4. Check palette consistency
                palette = img.getpalette()
                required_palette_len = self.palette_size * 3
                if palette is None or len(palette) < required_palette_len:
                    raise ValueError(f"Image {file} does not have a valid palette.")
                
                current_colormap = tuple(palette[:required_palette_len])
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
                img_blocks = split_to_blocks(img_data, block_width=self.block_width)
                all_blocks.append(img_blocks)
                
        if all_blocks:
            self.blocks = np.vstack(all_blocks)

    def subset(self, indices) -> "Dataset":
        """Returns a copy of this dataset that holds only the images at the given indices."""
        sub = copy.copy(self)
        indices = list(indices)
        sub.images = [self.images[i] for i in indices]
        sub.filenames = [self.filenames[i] for i in indices]
        sub.image_shapes = [self.image_shapes[i] for i in indices]
        if sub.images:
            sub.blocks = np.vstack([split_to_blocks(img, block_width=self.block_width) for img in sub.images])
        else:
            sub.blocks = np.empty((0, 8, self.block_width), dtype=np.uint8)
        return sub
