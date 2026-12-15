import argparse
import numpy as np

def parse_cost_matrix(matrix_str: str) -> np.ndarray:
    """
    Parses a string formatted like '0,1;1,0' or '0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0'
    into an NxN float array.
    """
    try:
        rows = matrix_str.strip().split(';')
        size = len(rows)
        if size < 2:
            raise ValueError("Must have at least 2 rows.")
        matrix = []
        for r in rows:
            cols = [float(x) for x in r.strip().split(',')]
            if len(cols) != size:
                raise ValueError(f"Each row must have exactly {size} columns.")
            matrix.append(cols)
        return np.array(matrix, dtype=float)
    except Exception as e:
        raise argparse.ArgumentTypeError(
            f"Invalid cost matrix format: {e}. Example formats: '0,1;1,0' or '0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0'"
        )

def parse_seeds(seeds_str: str) -> list:
    """Parses a comma-separated list of integer seeds, e.g. '0,1,2'."""
    try:
        seeds = [int(x) for x in seeds_str.split(",") if x.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid seed list: {e}. Example: '0,1,2'")
    if not seeds:
        raise argparse.ArgumentTypeError("Seed list must not be empty.")
    return seeds

def add_training_options(p: argparse.ArgumentParser) -> None:
    """Options shared by train and train-groups."""
    p.add_argument(
        "--algorithm",
        choices=["kmeans", "kmedoids"],
        default="kmeans",
        help="Clustering algorithm to use (default: kmeans)"
    )
    p.add_argument(
        "--glyphs",
        type=int,
        default=128,
        help="Number of glyphs/characters to generate (default: 128)"
    )
    p.add_argument(
        "--max-iters",
        type=int,
        default=100,
        help="Maximum training iterations (default: 100)"
    )
    p.add_argument(
        "--mode",
        choices=["antic45", "antic45_strict", "antic2"],
        default="antic45",
        help=(
            "Target character mode "
            "(antic45=4 px wide, 2 bpp; antic45_strict=ANTIC 4/5 with PF3 banking via char codes 128..255; "
            "antic2=8 px wide, 1 bpp)."
        )
    )
    p.add_argument(
        "--cost-matrix",
        type=parse_cost_matrix,
        default=None,
        help="Square cost matrix for Weighted Palette Distance (e.g. '0,1;1,0' or '0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0'). If omitted, Hamming Distance is used."
    )
    p.add_argument(
        "--metric",
        choices=["hamming", "perceptual"],
        default="hamming",
        help=(
            "Distance used to match blocks to glyphs. 'hamming' counts differing pixels "
            "(or uses --cost-matrix); 'perceptual' compares blurred colours, which suits dithered images "
            "(default: hamming)"
        )
    )
    p.add_argument("--blur", type=float, default=1.5,
                     help="Perceptual metric: blur strength in screen pixels, 0 = none (default: 1.5)")
    p.add_argument("--hamming-weight", type=float, default=0.25,
                     help="Perceptual metric: weight of the exact pixel-mismatch term (default: 0.25)")
    p.add_argument("--inverse", action="store_true",
                     help="ANTIC 2 only: also use each glyph in inverse video (screen codes 128..255), "
                          "so e.g. a solid block reuses the space glyph. Needs CHACTL bit 1 set (OS default).")
    p.add_argument("--glyph-grid", default=None, metavar="WxH",
                     help="Build every learned glyph from 'fat pixels' of WxH screen pixels, e.g. 2x2 "
                          "(4x4 cells in an ANTIC 2 glyph). Must divide the glyph size. Pinned glyphs are not affected.")
    p.add_argument("--atari-palette", default="pal",
                     help="Atari palette used to turn the image colours into colour register values: "
                          "'pal', 'ntsc' (generated approximations) or a 768-byte .pal/.act file from an emulator (default: pal)")
    p.add_argument("--init", choices=["kmeans++", "random"], default="kmeans++",
                     help="How starting glyphs are chosen (default: kmeans++, spreads seeds over different-looking blocks)")
    p.add_argument("--restarts", type=int, default=1,
                     help="Train this many times from different starting points and keep the best (default: 1)")
    p.add_argument("--refine", action="store_true",
                     help="After clustering, improve glyphs pixel by pixel to lower the total error")
    p.add_argument("--refine-passes", type=int, default=5, help="Maximum refinement passes (default: 5)")
    p.add_argument("--pin", default=None,
                     help="Glyphs to keep unchanged (font, digits, HUD): indexed .png in the target mode, or a "
                          "raw .bin/.fnt charset. They take the first character codes.")
    p.add_argument(
        "--optimize",
        action="store_true",
        help="Run iterative optimization to replace weak/unused glyphs"
    )
    p.add_argument(
        "--optimization-threshold",
        type=int,
        default=0,
        help="Usage threshold below or equal to which a glyph is considered 'weak' (default: 0)"
    )
    p.add_argument(
        "--max-optimization-iters",
        type=int,
        default=10,
        help="Maximum optimization iterations (default: 10)"
    )


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Atari ANTIC 4/5 Charset Trainer framework."
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommand to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model to find optimal glyphs")
    train_parser.add_argument("dataset", help="Path to input directory containing PNG images")
    train_parser.add_argument("output", help="Path to output directory to save charset.model")
    add_training_options(train_parser)

    # Train-groups command
    groups_parser = subparsers.add_parser(
        "train-groups",
        help="Train one charset per screen or per group of screens, with export and screen maps for each"
    )
    groups_parser.add_argument("dataset", help="Path to input directory containing PNG images")
    groups_parser.add_argument("output", help="Output directory; one subfolder per group is created")
    groups_parser.add_argument("--groups", type=int, default=0,
                               help="Number of groups to form automatically from similar screens "
                                    "(default: 0 = one charset per screen)")
    groups_parser.add_argument("--group-file", default=None,
                               help="Text file with groups given by hand, one per line: 'name: a.png b.png'")
    groups_parser.add_argument("--pattern", default="*.png",
                               help="Filename glob selecting images in the dataset folder (default: *.png)")
    groups_parser.add_argument("--pad", action="store_true",
                               help="Pad images whose size is not a block multiple instead of rejecting them")
    add_training_options(groups_parser)

    # Export command
    export_parser = subparsers.add_parser("export", help="Export a trained model to final files")
    export_parser.add_argument("output", help="Path to training output directory containing charset.model")
    export_parser.add_argument("--atari-palette", default=None,
                     help="Atari palette used to turn the image colours into colour register values: "
                          "'pal', 'ntsc' (generated approximations) or a 768-byte .pal/.act file from an emulator. Default: the mapping stored in the model")

    
    # Simulate command
    simulate_parser = subparsers.add_parser("simulate", help="Run simulation using a trained model")
    simulate_parser.add_argument("dataset", help="Path to original input directory")
    simulate_parser.add_argument("model", help="Path to the charset.model file")
    simulate_parser.add_argument("simulation", help="Path to directory where simulation PNGs will be saved")
    
    # Benchmark command
    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Train with fixed seeds and report reconstruction quality (for comparing trainer changes)"
    )
    bench_parser.add_argument("dataset", help="Path to input directory containing PNG images")
    bench_parser.add_argument("--mode", choices=["antic45", "antic2"], default="antic45",
                              help="Target character mode (default: antic45)")
    bench_parser.add_argument("--algorithm", choices=["kmeans", "kmedoids"], default="kmeans",
                              help="Clustering algorithm to use (default: kmeans)")
    bench_parser.add_argument("--glyphs", type=int, default=128, help="Number of glyphs (default: 128)")
    bench_parser.add_argument("--max-iters", type=int, default=100, help="Maximum training iterations (default: 100)")
    bench_parser.add_argument("--seeds", type=parse_seeds, default=[0, 1, 2],
                              help="Comma-separated random seeds, one training run each (default: 0,1,2)")
    bench_parser.add_argument("--cost-matrix", type=parse_cost_matrix, default=None,
                              help="Square cost matrix for Weighted Palette Distance (default: Hamming)")
    bench_parser.add_argument(
        "--metric",
        choices=["hamming", "perceptual"],
        default="hamming",
        help=(
            "Distance used to match blocks to glyphs. 'hamming' counts differing pixels "
            "(or uses --cost-matrix); 'perceptual' compares blurred colours, which suits dithered images "
            "(default: hamming)"
        )
    )
    bench_parser.add_argument("--blur", type=float, default=1.5,
                     help="Perceptual metric: blur strength in screen pixels, 0 = none (default: 1.5)")
    bench_parser.add_argument("--hamming-weight", type=float, default=0.25,
                     help="Perceptual metric: weight of the exact pixel-mismatch term (default: 0.25)")
    bench_parser.add_argument("--inverse", action="store_true",
                     help="ANTIC 2 only: also use each glyph in inverse video (screen codes 128..255), "
                          "so e.g. a solid block reuses the space glyph. Needs CHACTL bit 1 set (OS default).")
    bench_parser.add_argument("--glyph-grid", default=None, metavar="WxH",
                     help="Build every learned glyph from 'fat pixels' of WxH screen pixels, e.g. 2x2 "
                          "(4x4 cells in an ANTIC 2 glyph). Must divide the glyph size. Pinned glyphs are not affected.")
    bench_parser.add_argument("--init", choices=["kmeans++", "random"], default="kmeans++",
                     help="How starting glyphs are chosen (default: kmeans++, spreads seeds over different-looking blocks)")
    bench_parser.add_argument("--restarts", type=int, default=1,
                     help="Train this many times from different starting points and keep the best (default: 1)")
    bench_parser.add_argument("--refine", action="store_true",
                     help="After clustering, improve glyphs pixel by pixel to lower the total error")
    bench_parser.add_argument("--refine-passes", type=int, default=5, help="Maximum refinement passes (default: 5)")
    bench_parser.add_argument("--pin", default=None,
                     help="Glyphs to keep unchanged (font, digits, HUD): indexed .png in the target mode, or a "
                          "raw .bin/.fnt charset. They take the first character codes.")
    bench_parser.add_argument("--optimize", action="store_true", help="Run the weak-glyph optimizer after training")
    bench_parser.add_argument("--optimization-threshold", type=int, default=0,
                              help="Usage threshold for weak glyphs (default: 0)")
    bench_parser.add_argument("--max-optimization-iters", type=int, default=10,
                              help="Maximum optimization iterations (default: 10)")
    bench_parser.add_argument("--no-pad", action="store_true",
                              help="Reject images whose size is not a block multiple instead of padding them")
    bench_parser.add_argument("--pattern", default="*.png",
                              help="Filename glob selecting images in the dataset folder, e.g. 'fk-?.png' (default: *.png)")
    bench_parser.add_argument("--json", default=None, help="Optional path to save full results as JSON")

    return parser
