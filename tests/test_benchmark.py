import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from benchmark import run_benchmark, perceptual_error, evaluate_charset
from cli import get_parser
from dataset import Dataset
from metrics import HammingMetric

PALETTE4 = [0, 0, 0, 80, 80, 80, 160, 160, 160, 255, 255, 255]


def _save_png(path: str, data: np.ndarray, palette=PALETTE4) -> None:
    img = Image.fromarray(data.astype(np.uint8), mode="P")
    img.putpalette(palette + [0] * (768 - len(palette)))
    img.save(path)


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(1)
        _save_png(os.path.join(self.tmp.name, "a.png"), rng.integers(0, 4, (16, 16)))
        # Height 12 is not a multiple of 8: only accepted with padding.
        _save_png(os.path.join(self.tmp.name, "b.png"), rng.integers(0, 4, (12, 16)))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_padding_and_pattern(self) -> None:
        with self.assertRaises(ValueError):
            Dataset(self.tmp.name)
        ds = Dataset(self.tmp.name, pad=True)
        self.assertEqual(ds.image_shapes, [(16, 16), (16, 16)])
        self.assertTrue(np.all(ds.images[1][12:] == 0))
        only_a = Dataset(self.tmp.name, pattern="a*.png")
        self.assertEqual(only_a.filenames, ["a.png"])

    def test_perfect_charset_has_zero_error(self) -> None:
        ds = Dataset(self.tmp.name, pad=True)
        centroids = np.unique(ds.blocks, axis=0)
        ev = evaluate_charset(ds, centroids, HammingMetric())
        self.assertEqual(ev["pixel_error_pct"], 0.0)
        self.assertEqual(ev["perceptual_error"], 0.0)
        self.assertEqual(ev["worst_block_pct"], 0.0)

    def test_perceptual_error_is_blur_based(self) -> None:
        lut = np.array([0.0, 85.0, 170.0, 255.0])
        a = np.zeros((8, 8), dtype=np.uint8)
        a[::2, ::2] = 3
        shifted = np.roll(a, 1, axis=1)
        flat = np.zeros_like(a)
        # A shifted dither looks closer than wiping it out entirely.
        self.assertLess(perceptual_error(a, shifted, lut), perceptual_error(a, flat, lut))

    def test_seeds_are_reproducible(self) -> None:
        r1 = run_benchmark(self.tmp.name, glyphs=4, max_iters=10, seeds=[3, 4])
        r2 = run_benchmark(self.tmp.name, glyphs=4, max_iters=10, seeds=[3, 4])
        self.assertEqual(
            [r.pixel_error_pct for r in r1.runs], [r.pixel_error_pct for r in r2.runs]
        )
        self.assertEqual(r1.total_blocks, 16)  # two padded 16x16 images, 8 blocks each
        self.assertIn("pixel_error_pct", r1.to_dict()["summary"])

    def test_cli_parses_benchmark(self) -> None:
        args = get_parser().parse_args(["benchmark", "dir", "--seeds", "1,2", "--pattern", "fk-*.png"])
        self.assertEqual(args.seeds, [1, 2])
        self.assertEqual(args.pattern, "fk-*.png")


if __name__ == "__main__":
    unittest.main()
