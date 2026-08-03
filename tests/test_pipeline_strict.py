import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


class TestStrictModePipeline(unittest.TestCase):
    def test_full_pipeline_generates_pf3_bank_code(self) -> None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            output_dir = os.path.join(tmpdir, "out")
            sim_dir = os.path.join(tmpdir, "sim")
            os.makedirs(dataset_dir, exist_ok=True)

            image_data = np.full((8, 4), 3, dtype=np.uint8)
            img = Image.fromarray(image_data, mode="P")
            palette = [0, 0, 0, 85, 85, 85, 170, 170, 170, 255, 255, 255] + [0] * (768 - 12)
            img.putpalette(palette)
            img.save(os.path.join(dataset_dir, "img.png"))

            train_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "train",
                dataset_dir,
                output_dir,
                "--mode",
                "antic45_strict",
                "--glyphs",
                "1",
                "--algorithm",
                "kmedoids",
                "--max-iters",
                "10",
            ]
            train_result = subprocess.run(train_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(train_result.returncode, 0, msg=train_result.stderr)

            export_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "export",
                output_dir,
            ]
            export_result = subprocess.run(export_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(export_result.returncode, 0, msg=export_result.stderr)

            simulate_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "simulate",
                dataset_dir,
                os.path.join(output_dir, "charset.model"),
                sim_dir,
            ]
            simulate_result = subprocess.run(simulate_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(simulate_result.returncode, 0, msg=simulate_result.stderr)

            self.assertTrue(os.path.isfile(os.path.join(output_dir, "charset.bin")))
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "charset_mads.asm")))
            self.assertTrue(os.path.isfile(os.path.join(sim_dir, "img_screen.bin")))

            with open(os.path.join(sim_dir, "img_screen.bin"), "rb") as f:
                screen = f.read()
            self.assertEqual(screen, bytes([128]))

    def test_full_pipeline_prefers_low_bank_when_pf3_not_needed(self) -> None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = os.path.join(tmpdir, "dataset")
            output_dir = os.path.join(tmpdir, "out")
            sim_dir = os.path.join(tmpdir, "sim")
            os.makedirs(dataset_dir, exist_ok=True)

            # Use only palette value 2 in input; with one learned glyph this should prefer low bank.
            image_data = np.full((8, 4), 2, dtype=np.uint8)
            img = Image.fromarray(image_data, mode="P")
            palette = [0, 0, 0, 85, 85, 85, 170, 170, 170, 255, 255, 255] + [0] * (768 - 12)
            img.putpalette(palette)
            img.save(os.path.join(dataset_dir, "img.png"))

            train_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "train",
                dataset_dir,
                output_dir,
                "--mode",
                "antic45_strict",
                "--glyphs",
                "1",
                "--algorithm",
                "kmedoids",
                "--max-iters",
                "10",
            ]
            train_result = subprocess.run(train_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(train_result.returncode, 0, msg=train_result.stderr)

            export_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "export",
                output_dir,
            ]
            export_result = subprocess.run(export_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(export_result.returncode, 0, msg=export_result.stderr)

            simulate_cmd = [
                sys.executable,
                "-m",
                "atari_charset_trainer",
                "simulate",
                dataset_dir,
                os.path.join(output_dir, "charset.model"),
                sim_dir,
            ]
            simulate_result = subprocess.run(simulate_cmd, cwd=project_root, capture_output=True, text=True)
            self.assertEqual(simulate_result.returncode, 0, msg=simulate_result.stderr)

            with open(os.path.join(sim_dir, "img_screen.bin"), "rb") as f:
                screen = f.read()
            self.assertEqual(screen, bytes([0]))


if __name__ == "__main__":
    unittest.main()
