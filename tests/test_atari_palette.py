import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from atari_palette import colours_asm, generate_palette, load_palette, map_colours, nearest_colour

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAL4 = [0, 0, 0, 27, 78, 241, 248, 229, 20, 255, 255, 255]


class TestAtariPalette(unittest.TestCase):
    def test_generated_palettes(self) -> None:
        for std in ("pal", "ntsc"):
            p = generate_palette(std)
            self.assertEqual(p.shape, (256, 3))
            grey = p[0:16].astype(int)
            self.assertTrue(np.all(grey[:, 0] == grey[:, 1]) and np.all(grey[:, 1] == grey[:, 2]))
            self.assertLess(grey[0, 0], grey[14, 0])  # luminance increases
        with self.assertRaises(ValueError):
            generate_palette("secam")

    def test_nearest_colour_is_even_and_exact_for_palette_entries(self) -> None:
        p = generate_palette("pal")
        for code in (0x00, 0x0E, 0x94, 0x36, 0xC8):
            self.assertEqual(nearest_colour(p[code], p), code)
        self.assertEqual(nearest_colour([0, 0, 0], p) % 2, 0)

    def test_palette_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "my.pal")
            custom = np.zeros((256, 3), np.uint8)
            custom[0x42] = [200, 10, 10]
            custom.tofile(path)
            self.assertEqual(nearest_colour([210, 0, 0], load_palette(path)), 0x42)
            short = os.path.join(tmp, "short.pal")
            open(short, "wb").write(b"\x00" * 10)
            with self.assertRaises(ValueError):
                load_palette(short)

    def test_register_mapping_per_mode(self) -> None:
        m = map_colours(PAL4, "antic45")
        self.assertEqual([r["register"] for r in m["registers"]], ["COLBK", "COLPF0", "COLPF1", "COLPF2"])
        self.assertEqual(m["registers"][0]["atari"], "$00")
        self.assertEqual(m["registers"][3]["shadow"], "$2C6")
        strict = map_colours(PAL4, "antic45_strict")
        self.assertIn("COLPF3", [r["register"] for r in strict["registers"]])
        mono = map_colours([0, 0, 80, 200, 200, 255], "antic2")
        regs = {r["register"]: r for r in mono["registers"]}
        self.assertLess(regs["COLPF1"]["atari_value"], 16)  # luminance only
        self.assertEqual(regs["COLBK"]["atari"], regs["COLPF2"]["atari"])
        asm = colours_asm(m, "antic45")
        self.assertIn("sta $2C8", asm)
        self.assertIn("C_COLPF0 =", asm)

    def test_train_and_export_write_colours(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = os.path.join(tmp, "ds")
            os.makedirs(ds)
            img = Image.fromarray(np.indices((8, 8)).sum(0).astype(np.uint8) % 4, mode="P")
            img.putpalette(PAL4 + [0] * (768 - len(PAL4)))
            img.save(os.path.join(ds, "a.png"))
            out = os.path.join(tmp, "out")
            run = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), *a],
                                            check=True, capture_output=True, cwd=ROOT)
            run("train", ds, out, "--glyphs", "2", "--atari-palette", "ntsc")
            model = json.load(open(os.path.join(out, "charset.model")))
            self.assertEqual(model["atari_colors"]["palette"], "ntsc")
            self.assertEqual(len(model["atari_colors"]["registers"]), 4)
            run("export", out)
            self.assertIn("palette: ntsc", open(os.path.join(out, "colors.asm")).read())
            run("export", out, "--atari-palette", "pal")
            self.assertIn("palette: pal", open(os.path.join(out, "colors.asm")).read())


if __name__ == "__main__":
    unittest.main()
