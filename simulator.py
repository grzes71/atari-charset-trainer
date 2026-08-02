import os
import json
from typing import Optional, Tuple
import numpy as np
from PIL import Image
from blocks import split_to_blocks, reconstruct_from_blocks
from metrics import DistanceMetric, HammingMetric, WeightedPaletteMetric
from video_mode import get_mode_spec

def run_simulation(
    dataset_dir: str,
    model_path: str,
    simulation_dir: str,
    metric: Optional[DistanceMetric] = None
) -> None:
    """
    Loads a trained charset.model, reconstructs all images in dataset_dir,
    and outputs visual analysis files in simulation_dir.
    
    Args:
        dataset_dir: Directory containing input source images.
        model_path: Path to the trained charset.model file.
        simulation_dir: Directory where simulation visual files will be saved.
        metric: Pluggable distance metric instance. If None, it will load the metric
                details from the model (WeightedPaletteMetric or default to HammingMetric).
    """
    # 1. Load the charset model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
        
    with open(model_path, 'r', encoding='utf-8') as f:
        model_data = json.load(f)

    mode = model_data.get("mode", "antic45")
    mode_spec = get_mode_spec(mode)
        
    # Extract glyphs and colormap
    glyphs_data = model_data["glyphs"]
    palette_len = mode_spec.palette_size * 3
    colormap_flat = model_data["colormap"][:palette_len]
    colormap = [
        tuple(colormap_flat[i:i+3]) for i in range(0, palette_len, 3)
    ]
    
    # Reconstruct glyph bitmaps array: (K, 8, 4)
    centroids = np.array([g["bitmap"] for g in glyphs_data], dtype=np.uint8)
    
    # 2. Setup the distance metric
    if metric is None:
        # Check if cost matrix is stored in model
        if "cost_matrix" in model_data and model_data["cost_matrix"] is not None:
            cost_matrix = np.array(model_data["cost_matrix"], dtype=float)
            metric = WeightedPaletteMetric(cost_matrix)
        else:
            metric = HammingMetric()
            
    # Determine max cost for normalization in heatmap
    if isinstance(metric, WeightedPaletteMetric):
        max_cost = np.max(metric.cost_matrix)
        if max_cost == 0:
            max_cost = 1.0
    else:
        max_cost = 1.0

    # 3. Create simulation output directory
    os.makedirs(simulation_dir, exist_ok=True)
    
    # 4. Load dataset images
    files = sorted([f for f in os.listdir(dataset_dir) if f.lower().endswith('.png')])
    if not files:
        raise ValueError(f"No PNG files found in dataset directory: {dataset_dir}")
        
    for file in files:
        file_path = os.path.join(dataset_dir, file)
        with Image.open(file_path) as img:
            # Validate mode
            if img.mode != "P":
                continue
                
            w, h = img.size
            if w % mode_spec.block_width != 0 or h % 8 != 0:
                continue
                
            img_data = np.array(img)
            
            # Split to blocks: (N, 8, 4)
            blocks = split_to_blocks(img_data, block_width=mode_spec.block_width)
            
            # Find closest glyph for each block: (N, K)
            dists = metric.compute_distances_batch(blocks, centroids)
            labels = np.argmin(dists, axis=1)
            
            # Reconstruct blocks: (N, 8, 4)
            recon_blocks = centroids[labels]
            
            # Reconstruct full image array: (H, W)
            recon_data = reconstruct_from_blocks(recon_blocks, (h, w), block_width=mode_spec.block_width)
            
            # Get base name for output files
            base_name, _ = os.path.splitext(file)
            
            # Save original.png (indexed)
            orig_img = Image.fromarray(img_data, mode="P")
            # Flatten colormap for Pillow (pad to 768 elements)
            pillow_palette = list(colormap_flat) + [0] * (768 - len(colormap_flat))
            orig_img.putpalette(pillow_palette)
            orig_img.save(os.path.join(simulation_dir, f"{base_name}_original.png"))
            
            # Save reconstructed.png (indexed)
            recon_img = Image.fromarray(recon_data, mode="P")
            recon_img.putpalette(pillow_palette)
            recon_img.save(os.path.join(simulation_dir, f"{base_name}_reconstructed.png"))
            
            # Calculate mismatch mask
            mismatch = (img_data != recon_data)
            
            # Save difference_binary.png (RGB)
            # Black (0, 0, 0) where matching, Red (255, 0, 0) where mismatching
            diff_bin = np.zeros((h, w, 3), dtype=np.uint8)
            diff_bin[mismatch] = [255, 0, 0]
            diff_bin_img = Image.fromarray(diff_bin, mode="RGB")
            diff_bin_img.save(os.path.join(simulation_dir, f"{base_name}_difference_binary.png"))
            
            # Save difference_heatmap.png (Grayscale)
            diff_heat = np.zeros((h, w), dtype=np.uint8)
            if isinstance(metric, WeightedPaletteMetric):
                # Pixel-wise cost lookup
                costs = metric.cost_matrix[img_data, recon_data]
                diff_heat = np.clip(255 * costs / max_cost, 0, 255).astype(np.uint8)
            else:
                # Hamming difference (binary match/mismatch)
                diff_heat[mismatch] = 255
            diff_heat_img = Image.fromarray(diff_heat, mode="L")
            diff_heat_img.save(os.path.join(simulation_dir, f"{base_name}_difference_heatmap.png"))
            
            # Save overlay.png (RGB)
            # Convert original image to RGB first
            orig_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            for idx in range(mode_spec.palette_size):
                orig_rgb[img_data == idx] = colormap[idx]
                
            overlay = orig_rgb.copy()
            # Blend 50% original and 50% pure red on mismatches
            overlay[mismatch] = (0.5 * np.array([255, 0, 0]) + 0.5 * overlay[mismatch]).astype(np.uint8)
            overlay_img = Image.fromarray(overlay, mode="RGB")
            overlay_img.save(os.path.join(simulation_dir, f"{base_name}_overlay.png"))
            
            # Save raw screen layout: N bytes where N = H_blocks * W_blocks
            H_blocks = h // 8
            W_blocks = w // mode_spec.block_width
            labels_2d = labels.reshape(H_blocks, W_blocks)
            
            screen_bin_path = os.path.join(simulation_dir, f"{base_name}_screen.bin")
            with open(screen_bin_path, 'wb') as sf:
                sf.write(labels.astype(np.uint8).tobytes())
                
            # Save MADS assembly screen layout (dta b(...) statements per row)
            screen_asm_path = os.path.join(simulation_dir, f"{base_name}_screen.asm")
            with open(screen_asm_path, 'w', encoding='utf-8') as sf:
                sf.write(f"; Generated Screen Map for {file}\n")
                sf.write(f"; Dimensions: {W_blocks} x {H_blocks} characters\n\n")
                for row_idx in range(H_blocks):
                    row_vals = labels_2d[row_idx]
                    bytes_str = ",".join(f"${val:02X}" for val in row_vals)
                    sf.write(f"    dta b({bytes_str}) ; Screen Row {row_idx}\n")
