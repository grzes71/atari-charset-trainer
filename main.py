import os
import sys
import numpy as np
from cli import get_parser
from dataset import Dataset
from metrics import HammingMetric, WeightedPaletteMetric, PerceptualMetric
from fit import fit_charset, load_pinned_glyphs
from exporter import save_model, export_all
from simulator import run_simulation
from video_mode import get_mode_spec

def handle_train(args) -> None:
    print(f"Loading and validating dataset from '{args.dataset}'...")
    try:
        dataset = Dataset(args.dataset, mode=args.mode)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        sys.exit(1)

    mode_spec = get_mode_spec(args.mode)
    print(
        f"Target mode: {mode_spec.display_name} "
        f"({mode_spec.bits_per_pixel} bpp, block width {mode_spec.block_width})"
    )

    if mode_spec.supports_pf3_banking and args.glyphs > mode_spec.max_unique_glyphs:
        print(
            f"Error: mode '{args.mode}' supports at most {mode_spec.max_unique_glyphs} unique glyphs "
            f"because character codes 128..255 are used as PF3 bank aliases.",
            file=sys.stderr,
        )
        sys.exit(1)
        
    print(f"Dataset loaded. Total images: {len(dataset.images)}, Total blocks: {len(dataset.blocks)}")

    if args.cost_matrix is not None and args.cost_matrix.shape[0] != dataset.palette_size:
        print(
            f"Error: cost matrix size {args.cost_matrix.shape[0]}x{args.cost_matrix.shape[1]} does not match "
            f"mode palette size {dataset.palette_size}.",
            file=sys.stderr,
        )
        sys.exit(1)
    
    # Setup distance metric
    metric_config = None
    if args.metric == "perceptual":
        if args.cost_matrix is not None:
            print("Error: --cost-matrix cannot be combined with --metric perceptual.", file=sys.stderr)
            sys.exit(1)
        metric = PerceptualMetric(
            dataset.colormap,
            dataset.palette_size,
            pixel_aspect=mode_spec.pixel_aspect,
            hamming_weight=args.hamming_weight,
            blur=args.blur,
        )
        metric_config = metric.config()
        print(f"Using metric: Perceptual (blur {args.blur}, hamming weight {args.hamming_weight})")
    elif args.cost_matrix is not None:
        print("Using metric: Weighted Palette Distance")
        metric = WeightedPaletteMetric(args.cost_matrix)
    else:
        print("Using metric: Hamming Distance")
        metric = HammingMetric()
        
    algo_name = "K-Means" if args.algorithm == "kmeans" else "K-Medoids"
    print(f"Using algorithm: {algo_name} (max iterations: {args.max_iters}, init: {args.init}, restarts: {args.restarts})")

    fixed = None
    if args.pin:
        try:
            fixed = load_pinned_glyphs(args.pin, args.mode)
        except Exception as e:
            print(f"Error loading pinned glyphs: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"Pinned glyphs: {len(fixed)} from '{args.pin}' (character codes 0..{len(fixed) - 1})")

    print(f"Training started (target glyph count: {args.glyphs})...")
    try:
        glyphs, iterations = fit_charset(
            dataset.blocks,
            metric,
            args.glyphs,
            algorithm=args.algorithm,
            max_iters=args.max_iters,
            init=args.init,
            restarts=args.restarts,
            optimize=args.optimize,
            optimization_threshold=args.optimization_threshold,
            max_optimization_iters=args.max_optimization_iters,
            refine=args.refine,
            refine_passes=args.refine_passes,
            fixed_glyphs=fixed,
            palette_size=dataset.palette_size,
            log=print,
        )
    except ValueError as e:
        print(f"Error during training: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Training completed ({iterations} clustering iterations in the best run).")

    # Recalculate metrics for final report
    centroids = np.array([g.bitmap for g in glyphs], dtype=np.uint8)
    dists = metric.compute_distances_batch(dataset.blocks, centroids)
    labels = np.argmin(dists, axis=1)
    errors = dists[np.arange(len(dataset.blocks)), labels]
    
    avg_error = float(np.mean(errors))
    max_error = float(np.max(errors))
    
    # Recalculate usage count and error in glyph objects
    for idx, g in enumerate(glyphs):
        cluster_mask = (labels == idx)
        g.usage_count = int(np.sum(cluster_mask))
        if g.usage_count > 0:
            g.total_error = float(np.sum(errors[cluster_mask]))
        else:
            g.total_error = 0.0
            
    metrics_dict = {
        "average_reconstruction_error": avg_error,
        "maximum_reconstruction_error": max_error,
        "total_blocks": len(dataset.blocks),
        "total_images": len(dataset.images)
    }
    
    # Save the model
    model_path = os.path.join(args.output, "charset.model")
    print(f"Saving serialized model to '{model_path}'...")
    try:
        save_model(
            model_path,
            glyphs,
            dataset.colormap,
            args.mode,
            args.algorithm,
            iterations,
            metrics_dict,
            cost_matrix=args.cost_matrix,
            metric_config=metric_config
        )
        print("Model saved successfully.")
    except Exception as e:
        print(f"Error saving model: {e}", file=sys.stderr)
        sys.exit(1)

def handle_export(args) -> None:
    model_path = os.path.join(args.output, "charset.model")
    print(f"Loading model from '{model_path}' for export...")
    if not os.path.exists(model_path):
        print(f"Error: model file not found at '{model_path}'. Run 'train' first.", file=sys.stderr)
        sys.exit(1)
        
    try:
        export_all(model_path, args.output)
        print(f"All export assets successfully generated in '{args.output}':")
        print("  - charset.bin")
        print("  - charset_mads.asm")
        print("  - charset.dta")
        print("  - charset.png")
        print("  - glyph_usage.csv")
        print("  - training_report.txt")
    except Exception as e:
        print(f"Error during export: {e}", file=sys.stderr)
        sys.exit(1)

def handle_simulate(args) -> None:
    print(f"Running simulation...")
    print(f"  Dataset:    {args.dataset}")
    print(f"  Model:      {args.model}")
    print(f"  Simulation: {args.simulation}")
    try:
        run_simulation(args.dataset, args.model, args.simulation)
        print("Simulation completed. Reconstructed images and difference visualisations generated successfully.")
    except Exception as e:
        print(f"Error during simulation: {e}", file=sys.stderr)
        sys.exit(1)

def handle_benchmark(args) -> None:
    import json
    from benchmark import run_benchmark, format_report
    try:
        result = run_benchmark(
            args.dataset,
            mode=args.mode,
            algorithm=args.algorithm,
            glyphs=args.glyphs,
            max_iters=args.max_iters,
            seeds=args.seeds,
            cost_matrix=args.cost_matrix,
            optimize=args.optimize,
            optimization_threshold=args.optimization_threshold,
            max_optimization_iters=args.max_optimization_iters,
            pad=not args.no_pad,
            pattern=args.pattern,
            metric=args.metric,
            blur=args.blur,
            hamming_weight=args.hamming_weight,
            init=args.init,
            restarts=args.restarts,
            refine=args.refine,
            refine_passes=args.refine_passes,
            pin=args.pin,
        )
    except Exception as e:
        print(f"Error during benchmark: {e}", file=sys.stderr)
        sys.exit(1)
    print(format_report(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\nFull results saved to '{args.json}'.")

def main() -> None:
    parser = get_parser()
    args = parser.parse_args()
    
    if args.command == "train":
        handle_train(args)
    elif args.command == "export":
        handle_export(args)
    elif args.command == "simulate":
        handle_simulate(args)
    elif args.command == "benchmark":
        handle_benchmark(args)

if __name__ == "__main__":
    main()
