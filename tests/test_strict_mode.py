import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from cli import get_parser
from simulator import run_simulation
from video_mode import get_mode_spec


class TestStrictAntic45Mode(unittest.TestCase):
    def test_cli_accepts_strict_mode(self) -> None:
        parser = get_parser()
        args = parser.parse_args([
            "train",
            "dataset",
            "output",
            "--mode",
            "antic45_strict",
        ])
        self.assertEqual(args.mode, "antic45_strict")

    def test_mode_spec_pf3_banking_constraints(self) -> None:
        spec = get_mode_spec("antic45_strict")
        self.assertTrue(spec.supports_pf3_banking)
        self.assertEqual(spec.max_unique_glyphs, 128)

    def test_simulation_sets_high_bank_code_for_pf3_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            sim_dir = os.path.join(tmpdir, "sim")
            os.makedirs(dataset_dir, exist_ok=True)

            image_data = np.full((8, 4), 3, dtype=np.uint8)
            img = Image.fromarray(image_data, mode="P")
            palette = [0, 0, 0, 85, 85, 85, 170, 170, 170, 255, 255, 255] + [0] * (768 - 12)
            img.putpalette(palette)
            img.save(os.path.join(dataset_dir, "img.png"))

            model = {
                "mode": "antic45_strict",
                "supports_pf3_banking": True,
                "cost_matrix": None,
                "colormap": palette[:12],
                "glyphs": [
                    {
                        "bitmap": image_data.tolist(),
                    }
                ],
            }
            model_path = os.path.join(tmpdir, "charset.model")
            with open(model_path, "w", encoding="utf-8") as f:
                json.dump(model, f)

            run_simulation(dataset_dir, model_path, sim_dir)

            with open(os.path.join(sim_dir, "img_screen.bin"), "rb") as f:
                screen = f.read()
            self.assertEqual(screen, bytes([128]))

            recon = np.array(Image.open(os.path.join(sim_dir, "img_reconstructed.png")))
            np.testing.assert_array_equal(recon, image_data)

    def test_simulation_uses_low_bank_code_when_pf3_not_needed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            sim_dir = os.path.join(tmpdir, "sim")
            os.makedirs(dataset_dir, exist_ok=True)

            image_data = np.full((8, 4), 2, dtype=np.uint8)
            glyph_data = np.full((8, 4), 3, dtype=np.uint8)

            img = Image.fromarray(image_data, mode="P")
            palette = [0, 0, 0, 85, 85, 85, 170, 170, 170, 255, 255, 255] + [0] * (768 - 12)
            img.putpalette(palette)
            img.save(os.path.join(dataset_dir, "img.png"))

            model = {
                "mode": "antic45_strict",
                "supports_pf3_banking": True,
                "cost_matrix": None,
                "colormap": palette[:12],
                "glyphs": [
                    {
                        "bitmap": glyph_data.tolist(),
                    }
                ],
            }
            model_path = os.path.join(tmpdir, "charset.model")
            with open(model_path, "w", encoding="utf-8") as f:
                json.dump(model, f)

            run_simulation(dataset_dir, model_path, sim_dir)

            with open(os.path.join(sim_dir, "img_screen.bin"), "rb") as f:
                screen = f.read()
            self.assertEqual(screen, bytes([0]))

            recon = np.array(Image.open(os.path.join(sim_dir, "img_reconstructed.png")))
            np.testing.assert_array_equal(recon, image_data)


if __name__ == "__main__":
    unittest.main()
