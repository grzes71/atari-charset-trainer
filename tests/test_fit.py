import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from exporter import _pack_row
from fit import fit_charset, load_pinned_glyphs, refine_glyphs, total_error
from metrics import HammingMetric, PerceptualMetric
from trainer import KMeansTrainer, KMedoidsTrainer, best_pixel_colours

PAL = [0, 0, 0, 27, 78, 241, 248, 229, 20, 255, 255, 255]


def _blocks(n=200, seed=0, w=4, p=4):
    rng = np.random.default_rng(seed)
    # Structured data: a few base patterns plus noise, so clustering is meaningful.
    base = rng.integers(0, p, (6, 8, w))
    picks = base[rng.integers(0, 6, n)]
    noise = rng.random((n, 8, w)) < 0.1
    return np.where(noise, rng.integers(0, p, (n, 8, w)), picks).astype(np.uint8)


class TestKMeansUpdate(unittest.TestCase):
    def test_majority_vote_not_rounded_mean(self) -> None:
        # Colours 1 and 3 equally common: the rounded mean (2) is wrong for both.
        cluster = np.array([np.full((8, 4), 1), np.full((8, 4), 3), np.full((8, 4), 3)], dtype=np.uint8)
        result = best_pixel_colours(cluster, HammingMetric().pixel_cost_matrix(4))
        self.assertTrue(np.all(result == 3))

    def test_kmeans_converges_on_structured_data(self) -> None:
        np.random.seed(0)
        blocks = _blocks()
        _, _, iters = KMeansTrainer(HammingMetric(), max_iters=100, init="kmeans++").train(blocks, 6)
        self.assertLess(iters, 100)


class TestFixedGlyphsAndInit(unittest.TestCase):
    def test_fixed_glyphs_stay_in_front(self) -> None:
        blocks = _blocks()
        fixed = np.stack([np.zeros((8, 4)), np.full((8, 4), 2)]).astype(np.uint8)
        for cls in (KMeansTrainer, KMedoidsTrainer):
            np.random.seed(1)
            glyphs, _, _ = cls(HammingMetric(), max_iters=20, init="kmeans++").train(blocks, 8, fixed_glyphs=fixed)
            self.assertEqual(len(glyphs), 8)
            np.testing.assert_array_equal(glyphs[0].bitmap, fixed[0])
            np.testing.assert_array_equal(glyphs[1].bitmap, fixed[1])

    def test_too_many_fixed_glyphs(self) -> None:
        with self.assertRaises(ValueError):
            KMeansTrainer(HammingMetric()).train(_blocks(), 1, fixed_glyphs=np.zeros((2, 8, 4), np.uint8))

    def test_unknown_init(self) -> None:
        with self.assertRaises(ValueError):
            KMeansTrainer(HammingMetric(), init="bogus")


class TestRefine(unittest.TestCase):
    def test_refine_never_increases_error_and_keeps_fixed(self) -> None:
        blocks = _blocks(seed=3)
        metric = PerceptualMetric(PAL, 4, pixel_aspect=2.0)
        np.random.seed(0)
        glyphs, _, _ = KMedoidsTrainer(metric, max_iters=10).train(blocks, 8)
        cents = np.array([g.bitmap for g in glyphs])
        cents[0] = 0
        before = total_error(blocks, cents, metric)
        refined, _ = refine_glyphs(blocks, cents, metric, 4, n_fixed=1, passes=3)
        self.assertLessEqual(total_error(blocks, refined, metric), before + 1e-6)
        np.testing.assert_array_equal(refined[0], cents[0])

    def test_fit_charset_restarts_and_refine(self) -> None:
        np.random.seed(0)
        blocks = _blocks()
        glyphs, _ = fit_charset(blocks, HammingMetric(), 6, algorithm="kmedoids", restarts=2, refine=True)
        self.assertEqual(len(glyphs), 6)


class TestPinnedGlyphs(unittest.TestCase):
    def test_load_bin_round_trip_with_exporter_packing(self) -> None:
        glyphs = _blocks(n=5, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "font.bin")
            with open(path, "wb") as f:
                for g in glyphs:
                    f.write(bytes(_pack_row(row, 2) for row in g))
            loaded = load_pinned_glyphs(path, "antic45")
        expected = glyphs[np.sort(np.unique(glyphs.reshape(5, -1), axis=0, return_index=True)[1])]
        np.testing.assert_array_equal(loaded, expected)

    def test_load_png_unique_in_order(self) -> None:
        data = np.zeros((8, 16), dtype=np.uint8)
        data[:, 4:8] = 2
        data[:, 12:16] = 2  # duplicate of the second block
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hud.png")
            img = Image.fromarray(data, mode="P")
            img.putpalette(PAL + [0] * (768 - len(PAL)))
            img.save(path)
            loaded = load_pinned_glyphs(path, "antic45")
        self.assertEqual(len(loaded), 2)
        self.assertTrue(np.all(loaded[0] == 0) and np.all(loaded[1] == 2))


if __name__ == "__main__":
    unittest.main()
