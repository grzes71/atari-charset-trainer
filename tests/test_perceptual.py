import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from metrics import PerceptualMetric, HammingMetric, metric_from_config
from simulator import run_simulation
from exporter import save_model
from glyph import Glyph

PAL = [0, 0, 0, 27, 78, 241, 248, 229, 20, 255, 255, 255]


class TestPerceptualMetric(unittest.TestCase):
    def setUp(self) -> None:
        self.m = PerceptualMetric(PAL, 4, pixel_aspect=2.0, hamming_weight=0.0, blur=1.5)
        self.dither = np.zeros((8, 4), dtype=np.uint8)
        self.dither[::2, ::2] = 3

    def test_identical_blocks_have_zero_distance(self) -> None:
        self.assertAlmostEqual(self.m.compute_distance(self.dither, self.dither), 0.0, places=5)

    def test_shifted_dither_is_closer_than_lost_dither(self) -> None:
        shifted = np.roll(self.dither, 1, axis=0)
        flat = np.zeros_like(self.dither)
        self.assertLess(self.m.compute_distance(self.dither, shifted), self.m.compute_distance(self.dither, flat))

    def test_similar_colours_are_cheaper(self) -> None:
        black = np.zeros((8, 4), dtype=np.uint8)
        blue = np.ones((8, 4), dtype=np.uint8)
        white = np.full((8, 4), 3, dtype=np.uint8)
        # Hamming sees both swaps as equal; perceptual does not.
        self.assertLess(self.m.compute_distance(black, blue), self.m.compute_distance(black, white))

    def test_batch_matches_single_and_hamming_term(self) -> None:
        rng = np.random.default_rng(0)
        blocks = rng.integers(0, 4, (7, 8, 4)).astype(np.uint8)
        cents = rng.integers(0, 4, (3, 8, 4)).astype(np.uint8)
        m = PerceptualMetric(PAL, 4, pixel_aspect=2.0, hamming_weight=0.5)
        batch = m.compute_distances_batch(blocks, cents)
        self.assertEqual(batch.shape, (7, 3))
        self.assertAlmostEqual(batch[2, 1], m.compute_distance(blocks[2], cents[1]), places=4)
        no_ham = PerceptualMetric(PAL, 4, pixel_aspect=2.0, hamming_weight=0.0).compute_distances_batch(blocks, cents)
        ham = HammingMetric().compute_distances_batch(blocks, cents)
        np.testing.assert_allclose(batch, no_ham + 0.5 * ham, rtol=1e-5)

    def test_config_round_trip(self) -> None:
        m = PerceptualMetric(PAL, 4, pixel_aspect=2.0, hamming_weight=0.3, blur=1.0)
        rebuilt = metric_from_config(m.config(), PAL, 4)
        self.assertIsInstance(rebuilt, PerceptualMetric)
        self.assertEqual(rebuilt.config(), m.config())
        self.assertIsInstance(metric_from_config(None, PAL, 4), HammingMetric)

    def test_simulation_uses_saved_perceptual_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = np.zeros((8, 8), dtype=np.uint8)
            data[:, 4:] = 1  # right block is all blue
            img = Image.fromarray(data, mode="P")
            img.putpalette(PAL + [0] * (768 - len(PAL)))
            os.makedirs(os.path.join(tmp, "ds"))
            img.save(os.path.join(tmp, "ds", "a.png"))
            # Glyph 0 black, glyph 1 white: blue must map to black under the perceptual metric.
            glyphs = [Glyph(np.zeros((8, 4), dtype=np.uint8)), Glyph(np.full((8, 4), 3, dtype=np.uint8))]
            model = os.path.join(tmp, "charset.model")
            m = PerceptualMetric(PAL, 4, pixel_aspect=2.0, hamming_weight=0.0)
            save_model(model, glyphs, tuple(PAL), "antic45", "kmedoids", 1, {}, metric_config=m.config())
            self.assertEqual(json.load(open(model))["metric"]["type"], "perceptual")
            run_simulation(os.path.join(tmp, "ds"), model, os.path.join(tmp, "sim"))
            screen = open(os.path.join(tmp, "sim", "a_screen.bin"), "rb").read()
            self.assertEqual(list(screen), [0, 0])


if __name__ == "__main__":
    unittest.main()
