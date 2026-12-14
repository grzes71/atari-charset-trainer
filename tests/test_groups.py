import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from dataset import Dataset
from groups import auto_groups, parse_group_file, per_image_groups, image_blocks_of
from metrics import HammingMetric

PAL = [0, 0, 0, 27, 78, 241, 248, 229, 20, 255, 255, 255]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _save(path, data):
    img = Image.fromarray(data.astype(np.uint8), mode="P")
    img.putpalette(PAL + [0] * (768 - len(PAL)))
    img.save(path)


class TestGroups(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "ds")
        os.makedirs(self.dir)
        rng = np.random.default_rng(0)
        # Two "styles": stripes vs. checkers; similar screens should be grouped together.
        stripes = np.zeros((16, 16), np.uint8); stripes[::2] = 1
        checks = np.indices((16, 16)).sum(axis=0) % 2 * 3
        for name, base in (("a1", stripes), ("b1", checks), ("a2", stripes), ("b2", checks)):
            noisy = base.copy()
            mask = rng.random(base.shape) < 0.05
            noisy[mask] = 2
            _save(os.path.join(self.dir, f"{name}.png"), noisy)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_per_image_groups(self) -> None:
        self.assertEqual(per_image_groups(["x.png", "y.png"]), [("x", [0]), ("y", [1])])

    def test_auto_groups_put_similar_screens_together(self) -> None:
        ds = Dataset(self.dir)
        # One glyph per charset: only same-style screens can share one cheaply.
        groups = auto_groups(image_blocks_of(ds), 2, 1, HammingMetric())
        names = sorted(sorted(ds.filenames[i][0] for i in g) for g in groups)
        self.assertEqual(names, [["a", "a"], ["b", "b"]])

    def test_group_file_parsing_and_errors(self) -> None:
        files = ["a1.png", "a2.png", "b1.png"]
        path = os.path.join(self.tmp.name, "groups.txt")
        with open(path, "w") as f:
            f.write("# comment\nforest: a1.png a2.png\ncave: b1.png\n")
        self.assertEqual(parse_group_file(path, files), [("forest", [0, 1]), ("cave", [2])])
        with open(path, "w") as f:
            f.write("forest: a1.png\n")
        with self.assertRaises(ValueError):  # a2, b1 missing
            parse_group_file(path, files)
        with open(path, "w") as f:
            f.write("x: a1.png a2.png b1.png\ny: a1.png\n")
        with self.assertRaises(ValueError):  # a1 twice
            parse_group_file(path, files)

    def test_subset(self) -> None:
        ds = Dataset(self.dir)
        sub = ds.subset([1, 3])
        self.assertEqual(sub.filenames, [ds.filenames[1], ds.filenames[3]])
        self.assertEqual(len(sub.blocks), 2 * 8)
        self.assertEqual(len(ds.blocks), 4 * 8)

    def test_train_groups_cli_end_to_end(self) -> None:
        out = os.path.join(self.tmp.name, "out")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "main.py"), "train-groups", self.dir, out,
             "--groups", "2", "--glyphs", "4", "--max-iters", "10"],
            check=True, capture_output=True, cwd=ROOT,
        )
        report = json.load(open(os.path.join(out, "groups.json")))
        self.assertEqual(report["overall"]["groups"], 2)
        for g in report["groups"]:
            gdir = os.path.join(out, g["group"])
            self.assertTrue(os.path.exists(os.path.join(gdir, "charset.bin")))
            for img in g["images"]:
                base = os.path.splitext(img)[0]
                self.assertTrue(os.path.exists(os.path.join(gdir, "simulation", f"{base}_screen.bin")))


if __name__ == "__main__":
    unittest.main()
