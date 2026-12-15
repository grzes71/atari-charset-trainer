import os
import json
from typing import Optional, Tuple
import numpy as np
from PIL import Image
from blocks import split_to_blocks, reconstruct_from_blocks
from metrics import DistanceMetric, HammingMetric, WeightedPaletteMetric, metric_from_config
from video_mode import get_mode_spec


def _build_antic45_strict_low_bank_centroids(centroids: np.ndarray) -> np.ndarray:
    """Builds the PF2 bank rendering variant where value 3 is interpreted as PF2."""
    low_bank = centroids.copy()
    low_bank[low_bank == 3] = 2
    return low_bank

def run_simulation(
    dataset_dir: str,
    model_path: str,
    simulation_dir: str,
    metric: Optional[DistanceMetric] = None,
    files: Optional[list] = None,
    pad: bool = False,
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
    strict_pf3_banking = bool(
        model_data.get("supports_pf3_banking", False) or mode_spec.supports_pf3_banking
    )
        
    # Extract glyphs and colormap
    glyphs_data = model_data["glyphs"]
    palette_len = mode_spec.palette_size * 3
    colormap_flat = model_data["colormap"][:palette_len]
    colormap = [
        tuple(colormap_flat[i:i+3]) for i in range(0, palette_len, 3)
    ]
    
    # Reconstruct glyph bitmaps array: (K, 8, 4)
    centroids = np.array([g["bitmap"] for g in glyphs_data], dtype=np.uint8)
    if strict_pf3_banking and len(centroids) > 128:
        raise ValueError(
            f"Model contains {len(centroids)} glyphs, but strict ANTIC 4/5 PF3 banking supports at most 128 unique glyphs."
        )
    
    # 2. Setup the distance metric
    if metric is None:
        # Rebuild the metric the model was trained with (perceptual, weighted palette or Hamming)
        metric = metric_from_config(
            model_data.get("metric"),
            colormap_flat,
            mode_spec.palette_size,
            cost_matrix=model_data.get("cost_matrix"),
        )
            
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
    if files is None:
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
            img_data = np.array(img)
            if pad:
                w = -(-w // mode_spec.block_width) * mode_spec.block_width
                h = -(-h // 8) * 8
                if img_data.shape != (h, w):
                    padded = np.zeros((h, w), dtype=np.uint8)
                    padded[:img_data.shape[0], :img_data.shape[1]] = img_data
                    img_data = padded
            elif w % mode_spec.block_width != 0 or h % 8 != 0:
                continue
            
            # Split to blocks: (N, 8, 4)
            blocks = split_to_blocks(img_data, block_width=mode_spec.block_width)

            if strict_pf3_banking:
                # In strict ANTIC 4/5 mode, char codes 128..255 reuse glyph shapes 0..127
                # but route bit-pattern 11 to PF3 instead of PF2.
                low_bank_centroids = _build_antic45_strict_low_bank_centroids(centroids)
                high_bank_centroids = centroids

                dists_low = metric.compute_distances_batch(blocks, low_bank_centroids)
                dists_high = metric.compute_distances_batch(blocks, high_bank_centroids)

                best_low = np.argmin(dists_low, axis=1)
                best_high = np.argmin(dists_high, axis=1)
                rows = np.arange(len(blocks), dtype=np.intp)
                err_low = dists_low[rows, best_low]
                err_high = dists_high[rows, best_high]

                use_high_bank = err_high < err_low
                labels = np.where(use_high_bank, best_high, best_low).astype(np.intp)
                screen_codes = labels + use_high_bank.astype(np.intp) * 128

                recon_blocks = low_bank_centroids[best_low].copy()
                if np.any(use_high_bank):
                    recon_blocks[use_high_bank] = high_bank_centroids[best_high[use_high_bank]]
            else:
                # Find closest glyph for each block: (N, K)
                # Inverse-aware metrics (ANTIC 2 --inverse) may draw a glyph in inverse
                # video, which is screen code + 128.
                labels, inverted, recon_blocks, _ = metric.reconstruct(blocks, centroids)
                screen_codes = labels + inverted.astype(np.intp) * 128
            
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
            screen_codes_2d = screen_codes.reshape(H_blocks, W_blocks)
            
            screen_bin_path = os.path.join(simulation_dir, f"{base_name}_screen.bin")
            with open(screen_bin_path, 'wb') as sf:
                sf.write(screen_codes.astype(np.uint8).tobytes())
                
            # Save MADS assembly screen layout (dta b(...) statements per row)
            screen_asm_path = os.path.join(simulation_dir, f"{base_name}_screen.asm")
            with open(screen_asm_path, 'w', encoding='utf-8') as sf:
                sf.write(f"; Generated Screen Map for {file}\n")
                sf.write(f"; Dimensions: {W_blocks} x {H_blocks} characters\n\n")
                for row_idx in range(H_blocks):
                    row_vals = screen_codes_2d[row_idx]
                    bytes_str = ",".join(f"${val:02X}" for val in row_vals)
                    sf.write(f"    dta b({bytes_str}) ; Screen Row {row_idx}\n")
