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

def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Atari ANTIC 4/5 Charset Trainer framework."
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommand to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model to find optimal glyphs")
    train_parser.add_argument("dataset", help="Path to input directory containing PNG images")
    train_parser.add_argument("output", help="Path to output directory to save charset.model")
    train_parser.add_argument(
        "--algorithm",
        choices=["kmeans", "kmedoids"],
        default="kmeans",
        help="Clustering algorithm to use (default: kmeans)"
    )
    train_parser.add_argument(
        "--glyphs",
        type=int,
        default=128,
        help="Number of glyphs/characters to generate (default: 128)"
    )
    train_parser.add_argument(
        "--max-iters",
        type=int,
        default=100,
        help="Maximum training iterations (default: 100)"
    )
    train_parser.add_argument(
        "--mode",
        choices=["antic45", "antic45_strict", "antic2"],
        default="antic45",
        help=(
            "Target character mode "
            "(antic45=4 px wide, 2 bpp; antic45_strict=ANTIC 4/5 with PF3 banking via char codes 128..255; "
            "antic2=8 px wide, 1 bpp)."
        )
    )
    train_parser.add_argument(
        "--cost-matrix",
        type=parse_cost_matrix,
        default=None,
        help="Square cost matrix for Weighted Palette Distance (e.g. '0,1;1,0' or '0,1,2,3;1,0,1,2;2,1,0,1;3,2,1,0'). If omitted, Hamming Distance is used."
    )
    train_parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run iterative optimization to replace weak/unused glyphs"
    )
    train_parser.add_argument(
        "--optimization-threshold",
        type=int,
        default=0,
        help="Usage threshold below or equal to which a glyph is considered 'weak' (default: 0)"
    )
    train_parser.add_argument(
        "--max-optimization-iters",
        type=int,
        default=10,
        help="Maximum optimization iterations (default: 10)"
    )
    
    # Export command
    export_parser = subparsers.add_parser("export", help="Export a trained model to final files")
    export_parser.add_argument("output", help="Path to training output directory containing charset.model")
    
    # Simulate command
    simulate_parser = subparsers.add_parser("simulate", help="Run simulation using a trained model")
    simulate_parser.add_argument("dataset", help="Path to original input directory")
    simulate_parser.add_argument("model", help="Path to the charset.model file")
    simulate_parser.add_argument("simulation", help="Path to directory where simulation PNGs will be saved")
    
    return parser
