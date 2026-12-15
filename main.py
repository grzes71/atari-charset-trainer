import os
import sys
import numpy as np
from cli import get_parser
from dataset import Dataset
from metrics import HammingMetric, WeightedPaletteMetric, PerceptualMetric, InverseAwareMetric
from fit import fit_charset, load_pinned_glyphs, parse_glyph_grid
from trainer import check_glyph_grid
from atari_palette import map_colours
from exporter import save_model, export_all
from simulator import run_simulation
from video_mode import get_mode_spec

def _check_mode_and_metric(args, dataset, mode_spec):
    """Validates mode/metric options and builds the distance metric. Returns (metric, metric_config)."""
    if mode_spec.supports_pf3_banking and args.glyphs > mode_spec.max_unique_glyphs:
        print(
            f"Error: mode '{args.mode}' supports at most {mode_spec.max_unique_glyphs} unique glyphs "
            f"because character codes 128..255 are used as PF3 bank aliases.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.cost_matrix is not None and args.cost_matrix.shape[0] != dataset.palette_size:
        print(
            f"Error: cost matrix size {args.cost_matrix.shape[0]}x{args.cost_matrix.shape[1]} does not match "
            f"mode palette size {dataset.palette_size}.",
            file=sys.stderr,
        )
        sys.exit(1)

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
    if getattr(args, "inverse", False):
        if dataset.palette_size != 2:
            print("Error: --inverse is only available in --mode antic2 (inverse video of 1 bpp glyphs).",
                  file=sys.stderr)
            sys.exit(1)
        metric = InverseAwareMetric(metric, dataset.palette_size)
        metric_config = metric.config()
        print("Inverse video enabled: screen codes 128..255 show glyphs 0..127 inverted")
    try:
        args.glyph_grid_cell = parse_glyph_grid(getattr(args, "glyph_grid", None))
        check_glyph_grid(args.glyph_grid_cell, (8, mode_spec.block_width))
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    if args.glyph_grid_cell:
        cw, ch = args.glyph_grid_cell
        print(f"Glyph grid: fat pixels of {cw}x{ch} ({mode_spec.block_width // cw}x{8 // ch} cells per glyph)")
    return metric, metric_config


def _load_pins(args):
    if not args.pin:
        return None
    try:
        fixed = load_pinned_glyphs(args.pin, args.mode)
    except Exception as e:
        print(f"Error loading pinned glyphs: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Pinned glyphs: {len(fixed)} from '{args.pin}' (character codes 0..{len(fixed) - 1})")
    return fixed


def _train_and_save(args, dataset, metric, metric_config, fixed, output_dir):
    """Fits a charset on the dataset's blocks and saves output_dir/charset.model. Returns the centroids."""
    algo_name = "K-Means" if args.algorithm == "kmeans" else "K-Medoids"
    print(f"Using algorithm: {algo_name} (max iterations: {args.max_iters}, init: {args.init}, restarts: {args.restarts})")
    print(f"Training started (target glyph count: {args.glyphs}, blocks: {len(dataset.blocks)})...")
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
            glyph_grid=args.glyph_grid_cell,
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

    for idx, g in enumerate(glyphs):
        cluster_mask = (labels == idx)
        g.usage_count = int(np.sum(cluster_mask))
        g.total_error = float(np.sum(errors[cluster_mask])) if g.usage_count > 0 else 0.0

    metrics_dict = {
        "average_reconstruction_error": float(np.mean(errors)),
        "maximum_reconstruction_error": float(np.max(errors)),
        "total_blocks": len(dataset.blocks),
        "total_images": len(dataset.images)
    }

    try:
        atari_colors = map_colours(dataset.colormap, args.mode, args.atari_palette)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    print("Atari colours (" + atari_colors["palette"] + "): " + ", ".join(
        f"{r['register']}={r['atari']}" for r in atari_colors["registers"]))

    model_path = os.path.join(output_dir, "charset.model")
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
            metric_config=metric_config,
            glyph_grid=args.glyph_grid_cell,
            atari_colors=atari_colors
        )
        print("Model saved successfully.")
    except Exception as e:
        print(f"Error saving model: {e}", file=sys.stderr)
        sys.exit(1)
    return centroids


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
    print(f"Dataset loaded. Total images: {len(dataset.images)}, Total blocks: {len(dataset.blocks)}")
    metric, metric_config = _check_mode_and_metric(args, dataset, mode_spec)
    fixed = _load_pins(args)
    _train_and_save(args, dataset, metric, metric_config, fixed, args.output)


def handle_train_groups(args) -> None:
    import json
    from benchmark import evaluate_charset
    from groups import resolve_groups

    print(f"Loading and validating dataset from '{args.dataset}'...")
    try:
        dataset = Dataset(args.dataset, mode=args.mode, pad=args.pad, pattern=args.pattern)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        sys.exit(1)
    mode_spec = get_mode_spec(args.mode)
    print(f"Dataset loaded. Total images: {len(dataset.images)}, Total blocks: {len(dataset.blocks)}")
    metric, metric_config = _check_mode_and_metric(args, dataset, mode_spec)
    fixed = _load_pins(args)

    try:
        if not args.group_file and args.groups and args.groups < len(dataset.images):
            print(f"Finding {args.groups} groups of similar screens...")
        groups = resolve_groups(
            dataset, metric, args.glyphs,
            groups=args.groups, group_file=args.group_file, fixed_glyphs=fixed, log=print,
            glyph_grid=args.glyph_grid_cell,
        )
    except (ValueError, OSError) as e:
        print(f"Error forming groups: {e}", file=sys.stderr)
        sys.exit(1)

    summary = []
    for name, members in groups:
        sub = dataset.subset(members)
        group_dir = os.path.join(args.output, name)
        print(f"\n=== Group '{name}': {', '.join(sub.filenames)} ===")
        centroids = _train_and_save(args, sub, metric, metric_config, fixed, group_dir)
        model_path = os.path.join(group_dir, "charset.model")
        export_all(model_path, group_dir)
        run_simulation(args.dataset, model_path, os.path.join(group_dir, "simulation"),
                       files=sub.filenames, pad=args.pad)
        ev = evaluate_charset(sub, centroids, metric)
        summary.append({
            "group": name,
            "images": sub.filenames,
            "pixel_error_pct": ev["pixel_error_pct"],
            "perceptual_error": ev["perceptual_error"],
            "unused_glyphs": ev["unused_glyphs"],
            "pixels": int(sum(img.size for img in sub.images)),
        })

    total_pixels = sum(g["pixels"] for g in summary)
    overall = {
        "groups": len(summary),
        "charset_bytes": len(summary) * args.glyphs * 8,
        "pixel_error_pct": sum(g["pixel_error_pct"] * g["pixels"] for g in summary) / total_pixels,
        "perceptual_error": sum(g["perceptual_error"] * g["pixels"] for g in summary) / total_pixels,
    }
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "groups.json"), "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "groups": summary}, f, indent=2)

    lines = [f"{'group':<16}{'pixel_err%':>12}{'perceptual':>12}  images"]
    for g in summary:
        lines.append(f"{g['group']:<16}{g['pixel_error_pct']:>12.2f}{g['perceptual_error']:>12.2f}  {' '.join(g['images'])}")
    lines.append(f"{'overall':<16}{overall['pixel_error_pct']:>12.2f}{overall['perceptual_error']:>12.2f}"
                 f"  {overall['groups']} charsets, {overall['charset_bytes']} bytes")
    report = "\n".join(lines)
    with open(os.path.join(args.output, "groups_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print("\n" + report)
    print(f"\nPer-group charsets, exports and screen maps written to '{args.output}'.")


def handle_export(args) -> None:
    model_path = os.path.join(args.output, "charset.model")
    print(f"Loading model from '{model_path}' for export...")
    if not os.path.exists(model_path):
        print(f"Error: model file not found at '{model_path}'. Run 'train' first.", file=sys.stderr)
        sys.exit(1)
        
    try:
        export_all(model_path, args.output, atari_palette=args.atari_palette)
        print(f"All export assets successfully generated in '{args.output}':")
        print("  - charset.bin")
        print("  - charset_mads.asm")
        print("  - charset.dta")
        print("  - colors.asm")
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
            inverse=args.inverse,
            glyph_grid=args.glyph_grid,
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
    elif args.command == "train-groups":
        handle_train_groups(args)
    elif args.command == "export":
        handle_export(args)
    elif args.command == "simulate":
        handle_simulate(args)
    elif args.command == "benchmark":
        handle_benchmark(args)

if __name__ == "__main__":
    main()
