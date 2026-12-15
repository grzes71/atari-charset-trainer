import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from fit import fit_charset, refine_glyphs, total_error
from metrics import HammingMetric, InverseAwareMetric, PerceptualMetric, metric_from_config
from trainer import KMeansTrainer, KMedoidsTrainer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAL2 = [0, 0, 0, 255, 255, 255]


class TestInverseAwareMetric(unittest.TestCase):
    def setUp(self) -> None:
        self.m = InverseAwareMetric(HammingMetric())
        self.empty = np.zeros((8, 8), np.uint8)
        self.full = np.ones((8, 8), np.uint8)

    def test_full_block_matches_inverted_space(self) -> None:
        self.assertEqual(self.m.compute_distance(self.full, self.empty), 0.0)
        labels, inverted, recon, err = self.m.reconstruct(self.full[None], self.empty[None])
        self.assertEqual(labels[0], 0)
        self.assertTrue(inverted[0])
        np.testing.assert_array_equal(recon[0], self.full)
        self.assertEqual(err[0], 0.0)

    def test_prefers_normal_on_tie_and_align_flips(self) -> None:
        _, inverted, _, _ = self.m.reconstruct(self.empty[None], self.empty[None])
        self.assertFalse(inverted[0])
        aligned = self.m.align(np.stack([self.full, self.empty]), self.empty)
        np.testing.assert_array_equal(aligned, np.stack([self.empty, self.empty]))

    def test_only_two_colours(self) -> None:
        with self.assertRaises(ValueError):
            InverseAwareMetric(HammingMetric(), palette_size=4)

    def test_config_round_trip(self) -> None:
        cfg = InverseAwareMetric(PerceptualMetric(PAL2, 2, hamming_weight=0.5), 2).config()
        rebuilt = metric_from_config(cfg, PAL2, 2)
        self.assertIsInstance(rebuilt, InverseAwareMetric)
        self.assertIsInstance(rebuilt.base, PerceptualMetric)
        self.assertEqual(rebuilt.base.hamming_weight, 0.5)
        self.assertIsInstance(metric_from_config({"type": "hamming", "inverse": True}, PAL2, 2).base, HammingMetric)


class TestInverseTraining(unittest.TestCase):
    def _blocks(self):
        rng = np.random.default_rng(0)
        shapes = rng.integers(0, 2, (3, 8, 8)).astype(np.uint8)
        # Each shape appears both normal and inverted: 3 glyphs suffice with inverse video.
        both = np.concatenate([shapes, 1 - shapes])
        return both[rng.integers(0, 6, 120)].astype(np.uint8)

    def test_one_glyph_covers_shape_and_its_inverse(self) -> None:
        blocks = self._blocks()
        m = InverseAwareMetric(HammingMetric())
        for cls in (KMeansTrainer, KMedoidsTrainer):
            best = min(
                total_error(blocks, np.array([g.bitmap for g in self._train(cls, m, blocks, s)]), m)
                for s in range(5)
            )
            self.assertEqual(best, 0.0, cls.__name__)
        # Without inverse video 3 glyphs cannot cover 6 distinct shapes.
        plain = HammingMetric()
        np.random.seed(0)
        glyphs, _ = fit_charset(blocks, plain, 3, restarts=3)
        self.assertGreater(total_error(blocks, np.array([g.bitmap for g in glyphs]), plain), 0.0)

    @staticmethod
    def _train(cls, m, blocks, seed):
        np.random.seed(seed)
        glyphs, _, _ = cls(m, max_iters=50).train(blocks, 3)
        return glyphs

    def test_refine_with_inverse_never_worse(self) -> None:
        blocks = self._blocks()
        m = InverseAwareMetric(HammingMetric())
        start = blocks[:3].copy()
        refined, _ = refine_glyphs(blocks, start, m, 2)
        self.assertLessEqual(total_error(blocks, refined, m), total_error(blocks, start, m))


class TestInverseCli(unittest.TestCase):
    def test_train_simulate_uses_codes_above_128(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = os.path.join(tmp, "ds")
            os.makedirs(ds)
            data = np.zeros((8, 16), np.uint8)
            data[:, 8:] = 1  # empty block, then solid block
            img = Image.fromarray(data, mode="P")
            img.putpalette(PAL2 + [128, 128, 128, 200, 200, 200] + [0] * (768 - len(PAL2) - 6))
            img.save(os.path.join(ds, "a.png"))
            out = os.path.join(tmp, "out")
            run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), *a],
                                            check=True, capture_output=True, cwd=ROOT)
            run("train", ds, out, "--mode", "antic2", "--glyphs", "1", "--inverse")
            run("simulate", ds, os.path.join(out, "charset.model"), os.path.join(out, "sim"))
            codes = list(open(os.path.join(out, "sim", "a_screen.bin"), "rb").read())
            self.assertEqual(sorted(codes), [0, 128])
            bad = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "train", ds, out, "--inverse"],
                                 capture_output=True, cwd=ROOT)
            self.assertNotEqual(bad.returncode, 0)  # antic45 + --inverse is rejected
            self.assertIn(b"--inverse is only available", bad.stderr)


if __name__ == "__main__":
    unittest.main()
