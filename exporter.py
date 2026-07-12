import os
import json
import csv
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
from glyph import Glyph

def save_model(
    model_path: str,
    glyphs: List[Glyph],
    colormap: Tuple[int, ...],
    algorithm: str,
    total_iterations: int,
    training_metrics: dict,
    cost_matrix: Optional[np.ndarray] = None
) -> None:
    """Serializes the trained charset and metadata to a JSON model file."""
    model_data = {
        "algorithm": algorithm,
        "total_iterations": total_iterations,
        "colormap": list(colormap),
        "cost_matrix": cost_matrix.tolist() if cost_matrix is not None else None,
        "metrics": training_metrics,
        "glyphs": [
            {
                "bitmap": g.bitmap.tolist(),
                "histogram": g.histogram.tolist(),
                "edge_map": g.edge_map.tolist(),
                "complexity": float(g.complexity),
                "usage_count": int(g.usage_count),
                "total_error": float(g.total_error)
            }
            for g in glyphs
        ]
    }
    
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    with open(model_path, 'w', encoding='utf-8') as f:
        json.dump(model_data, f, indent=4)

def load_model(model_path: str) -> dict:
    """Loads a serialized charset model from JSON."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    with open(model_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def export_all(model_path: str, output_dir: str) -> None:
    """Reads a charset.model and generates all export formats in the output directory."""
    model_data = load_model(model_path)
    
    glyphs_data = model_data["glyphs"]
    colormap_flat = model_data["colormap"]
    num_glyphs = len(glyphs_data)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Export charset.bin
    bin_path = os.path.join(output_dir, "charset.bin")
    bin_bytes = bytearray()
    
    for g in glyphs_data:
        bitmap = np.array(g["bitmap"], dtype=np.uint8)
        # Each glyph has 8 rows of 4 pixels
        for row in range(8):
            p0, p1, p2, p3 = bitmap[row]
            row_byte = (p0 << 6) | (p1 << 4) | (p2 << 2) | p3
            bin_bytes.append(row_byte)
            
    with open(bin_path, 'wb') as f:
        f.write(bin_bytes)
        
    # 2. Export charset_mads.asm
    asm_path = os.path.join(output_dir, "charset_mads.asm")
    with open(asm_path, 'w', encoding='utf-8') as f:
        f.write("; Generated Atari ANTIC 4/5 Charset (MADS format)\n")
        f.write(f"; Glyphs: {num_glyphs}\n\n")
        f.write("CHARSET\n")
        
        for idx, g in enumerate(glyphs_data):
            bitmap = np.array(g["bitmap"], dtype=np.uint8)
            row_bytes = []
            for row in range(8):
                p0, p1, p2, p3 = bitmap[row]
                row_byte = (p0 << 6) | (p1 << 4) | (p2 << 2) | p3
                row_bytes.append(f"${row_byte:02X}")
            bytes_str = ", ".join(row_bytes)
            f.write(f"    .byte {bytes_str} ; Glyph {idx}\n")
            
    # 3. Export charset.dta
    dta_path = os.path.join(output_dir, "charset.dta")
    with open(dta_path, 'w', encoding='utf-8') as f:
        f.write("; Generated Atari ANTIC 4/5 Charset (MADS dta format)\n")
        f.write(f"; Glyphs: {num_glyphs}\n\n")
        
        for idx, g in enumerate(glyphs_data):
            bitmap = np.array(g["bitmap"], dtype=np.uint8)
            row_bytes = []
            for row in range(8):
                p0, p1, p2, p3 = bitmap[row]
                row_byte = (p0 << 6) | (p1 << 4) | (p2 << 2) | p3
                row_bytes.append(f"${row_byte:02X}")
            bytes_str = ",".join(row_bytes)
            f.write(f"    dta b({bytes_str}) ; Glyph {idx}\n")
            
    # 4. Export charset.png (visual grid layout)
    # Arrange glyphs in a grid with 16 columns
    num_cols = 16
    num_rows = int(np.ceil(num_glyphs / num_cols))
    
    grid_data = np.zeros((num_rows * 8, num_cols * 4), dtype=np.uint8)
    for idx, g in enumerate(glyphs_data):
        r = idx // num_cols
        c = idx % num_cols
        bitmap = np.array(g["bitmap"], dtype=np.uint8)
        grid_data[r*8:(r+1)*8, c*4:(c+1)*4] = bitmap
        
    png_img = Image.fromarray(grid_data, mode="P")
    pillow_palette = colormap_flat + [0] * (768 - len(colormap_flat))
    png_img.putpalette(pillow_palette)
    
    # Scale up for readability (nearest neighbor to prevent blur)
    scale_factor = 8
    scaled_img = png_img.resize(
        (num_cols * 4 * scale_factor, num_rows * 8 * scale_factor),
        resample=Image.Resampling.NEAREST
    )
    scaled_img.save(os.path.join(output_dir, "charset.png"))
    
    # 5. Export glyph_usage.csv
    csv_path = os.path.join(output_dir, "glyph_usage.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["glyph_index", "usage_count", "complexity", "total_error"])
        for idx, g in enumerate(glyphs_data):
            writer.writerow([idx, g["usage_count"], g["complexity"], g["total_error"]])
            
    # 6. Export training_report.txt
    metrics = model_data["metrics"]
    usages = [g["usage_count"] for g in glyphs_data]
    unused_count = sum(1 for u in usages if u == 0)
    
    # Identify top 10 most used glyphs
    sorted_usages = sorted(enumerate(usages), key=lambda x: x[1], reverse=True)
    top_10 = sorted_usages[:10]
    
    report_path = os.path.join(output_dir, "training_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("Atari ANTIC 4/5 Charset Training Report\n")
        f.write("=======================================\n\n")
        f.write(f"Algorithm:           {model_data['algorithm'].upper()}\n")
        f.write(f"Total Iterations:    {model_data['total_iterations']}\n")
        f.write(f"Glyph Count:         {num_glyphs}\n\n")
        
        f.write("Dataset Metrics:\n")
        f.write("----------------\n")
        f.write(f"Processed Images:    {metrics.get('total_images', 'N/A')}\n")
        f.write(f"Processed Blocks:    {metrics.get('total_blocks', 'N/A')}\n\n")
        
        f.write("Reconstruction Error:\n")
        f.write("---------------------\n")
        f.write(f"Average Error:       {metrics.get('average_reconstruction_error', 0.0):.4f}\n")
        f.write(f"Maximum Error:       {metrics.get('maximum_reconstruction_error', 0.0):.4f}\n\n")
        
        f.write("Usage Statistics:\n")
        f.write("-----------------\n")
        f.write(f"Unused Glyphs:       {unused_count} / {num_glyphs} ({unused_count / num_glyphs * 100:.1f}%)\n\n")
        
        f.write("Top 10 Most Frequently Used Glyphs:\n")
        for i, (g_idx, count) in enumerate(top_10):
            complexity = glyphs_data[g_idx]["complexity"]
            f.write(f"  {i+1:2d}. Glyph #{g_idx:<3d} | Usage: {count:<5d} | Complexity: {complexity:.1f}\n")
        
        f.write("\nGlyph Usage Histogram:\n")
        f.write("----------------------\n")
        # Visual text histogram of usages
        for i in range(0, num_glyphs, 8):
            row_usages = usages[i:i+8]
            usages_str = " ".join(f"{u:4d}" for u in row_usages)
            f.write(f"  Glyphs {i:3d}-{i+7:3d}: {usages_str}\n")
