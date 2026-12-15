import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from fit import fit_charset, parse_glyph_grid, refine_glyphs
from metrics import HammingMetric, InverseAwareMetric
from trainer import KMeansTrainer, best_pixel_colours, check_glyph_grid, project_to_grid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def on_grid(glyph, cw, ch):
    h, w = glyph.shape
    cells = glyph.reshape(h // ch, ch, w // cw, cw)
    return bool(np.all(cells == cells[:, :1, :, :1]))


def _blocks(n=150, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 2, (5, 8, 8))
    noise = rng.random((n, 8, 8)) < 0.15
    return np.where(noise, 1 - base[rng.integers(0, 5, n)], base[rng.integers(0, 5, n)]).astype(np.uint8)


class TestGlyphGrid(unittest.TestCase):
    def test_parse_and_check(self) -> None:
        self.assertEqual(parse_glyph_grid("2x2"), (2, 2))
        self.assertEqual(parse_glyph_grid("4X2"), (4, 2))
        self.assertIsNone(parse_glyph_grid(None))
        with self.assertRaises(ValueError):
            parse_glyph_grid("2by2")
        check_glyph_grid((2, 2), (8, 8))
        check_glyph_grid((2, 4), (8, 4))
        with self.assertRaises(ValueError):
            check_glyph_grid((3, 3), (8, 8))

    def test_cell_majority_vote(self) -> None:
        block = np.zeros((8, 8), np.uint8)
        block[0, 0] = block[0, 1] = block[1, 0] = 1  # 3 of 4 pixels in the top-left 2x2 cell
        block[2, 2] = 1  # 1 of 4 in another cell
        g = best_pixel_colours(block[None], HammingMetric().pixel_cost_matrix(2), (2, 2))
        self.assertTrue(np.all(g[:2, :2] == 1))
        self.assertEqual(int(g.sum()), 4)
        self.assertTrue(on_grid(g, 2, 2))

    def test_trained_glyphs_are_on_grid_and_pins_untouched(self) -> None:
        blocks = _blocks()
        pin = np.zeros((1, 8, 8), np.uint8)
        pin[0, 3, 3] = 1  # deliberately off-grid
        metric = InverseAwareMetric(HammingMetric())
        for algorithm in ("kmeans", "kmedoids"):
            for refine in (False, True):
                np.random.seed(0)
                glyphs, _ = fit_charset(blocks, metric, 8, algorithm=algorithm, refine=refine,
                                        fixed_glyphs=pin, glyph_grid=(2, 2), palette_size=2)
                np.testing.assert_array_equal(glyphs[0].bitmap, pin[0])
                for g in glyphs[1:]:
                    self.assertTrue(on_grid(g.bitmap, 2, 2), (algorithm, refine))

    def test_1x1_grid_equals_no_grid(self) -> None:
        blocks = _blocks()
        np.random.seed(3)
        a, _, _ = KMeansTrainer(HammingMetric(), init="kmeans++").train(blocks, 6)
        np.random.seed(3)
        b, _, _ = KMeansTrainer(HammingMetric(), init="kmeans++", glyph_grid=(1, 1)).train(blocks, 6)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.bitmap, y.bitmap)

    def test_refine_keeps_grid(self) -> None:
        blocks = _blocks(seed=2)
        cost = HammingMetric().pixel_cost_matrix(2)
        start = project_to_grid(blocks[:4].copy(), cost, (4, 2))
        refined, _ = refine_glyphs(blocks, start, HammingMetric(), 2, glyph_grid=(4, 2))
        for g in refined:
            self.assertTrue(on_grid(g, 4, 2))

    def test_cli_saves_grid_and_rejects_bad_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = os.path.join(tmp, "ds")
            os.makedirs(ds)
            img = Image.fromarray(_blocks(n=4).reshape(2, 2, 8, 8).transpose(0, 2, 1, 3).reshape(16, 16), mode="P")
            img.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
            img.save(os.path.join(ds, "a.png"))
            out = os.path.join(tmp, "out")
            cmd = [sys.executable, os.path.join(ROOT, "main.py"), "train", ds, out, "--mode", "antic2",
                   "--glyphs", "2", "--inverse"]
            subprocess.run(cmd + ["--glyph-grid", "2x2"], check=True, capture_output=True, cwd=ROOT)
            model = json.load(open(os.path.join(out, "charset.model")))
            self.assertEqual(model["glyph_grid"], [2, 2])
            for g in model["glyphs"]:
                self.assertTrue(on_grid(np.array(g["bitmap"]), 2, 2))
            bad = subprocess.run(cmd + ["--glyph-grid", "3x3"], capture_output=True, cwd=ROOT)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"does not tile", bad.stderr)


if __name__ == "__main__":
    unittest.main()
