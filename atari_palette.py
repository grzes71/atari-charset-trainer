"""
Atari colour registers for the image palette.

Maps each RGB colour of the training images' palette to the nearest colour the Atari
can show, and assigns it to the colour register that the mode uses for that pixel value.

Palettes:
  * "pal" / "ntsc": generated approximations (YUV model: 16 hues x 8 luminances). They are
    close to common emulator palettes but not identical to any of them.
  * a palette file: 768 bytes (256 x RGB, e.g. exported from Altirra or atari800, .pal/.act)
    for an exact match with the palette you use.

Atari colour byte = hue * 16 + luminance (luminance uses bits 1..3, so 0, 2, ..., 14).
"""
import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from video_mode import get_mode_spec

# Shadow registers (OS copies them to GTIA every frame)
SHADOW = {
    "COLPF0": 0x2C4,
    "COLPF1": 0x2C5,
    "COLPF2": 0x2C6,
    "COLPF3": 0x2C7,
    "COLBK": 0x2C8,
}

# Hue angle model: (angle of hue 1 in degrees, step per hue in degrees)
_HUE_MODELS = {
    "ntsc": (180.0, -25.7),
    "pal": (171.0, -23.6),
}


def generate_palette(standard: str = "pal") -> np.ndarray:
    """Returns a (256, 3) uint8 RGB palette approximation for 'pal' or 'ntsc'."""
    standard = standard.lower()
    if standard not in _HUE_MODELS:
        raise ValueError(f"Unknown Atari palette '{standard}', use 'pal', 'ntsc' or a .pal file.")
    start, step = _HUE_MODELS[standard]
    pal = np.zeros((256, 3), dtype=float)
    for hue in range(16):
        for lum in range(16):
            y = 0.04 + 0.92 * (lum & 0x0E) / 14.0
            if hue == 0:
                u = v = 0.0
            else:
                angle = math.radians(start + (hue - 1) * step)
                sat = 0.22
                u, v = sat * math.cos(angle), sat * math.sin(angle)
            r = y + 1.140 * v
            g = y - 0.395 * u - 0.581 * v
            b = y + 2.032 * u
            pal[hue * 16 + lum] = np.clip([r, g, b], 0.0, 1.0) * 255.0
    return np.round(pal).astype(np.uint8)


def load_palette(source: str = "pal") -> np.ndarray:
    """'pal' / 'ntsc' -> generated palette; anything else is read as a 768-byte palette file."""
    if source.lower() in _HUE_MODELS:
        return generate_palette(source)
    if not os.path.exists(source):
        raise ValueError(f"Atari palette file not found: {source}")
    data = np.frombuffer(open(source, "rb").read(), dtype=np.uint8)
    if len(data) < 768:
        raise ValueError(f"Atari palette file {source} must hold 256 RGB colours (768 bytes), got {len(data)}.")
    return data[:768].reshape(256, 3).copy()


def _distance(rgb: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """'Redmean' weighted RGB distance, cheap and closer to perception than plain RGB."""
    c = candidates.astype(float)
    t = np.asarray(rgb, dtype=float)
    rmean = (c[:, 0] + t[0]) / 2.0
    d = c - t
    return np.sqrt((2 + rmean / 256) * d[:, 0] ** 2 + 4 * d[:, 1] ** 2 + (2 + (255 - rmean) / 256) * d[:, 2] ** 2)


def nearest_colour(rgb: Sequence[int], palette: np.ndarray, allowed: Optional[Sequence[int]] = None) -> int:
    """Atari colour byte (even luminance) closest to rgb, optionally among allowed bytes only."""
    codes = np.array(allowed if allowed is not None else [c for c in range(256) if c % 2 == 0])
    return int(codes[np.argmin(_distance(np.asarray(rgb), palette[codes]))])


def _entry(index, register, rgb, code, palette, note=None) -> dict:
    e = {
        "index": index,
        "register": register,
        "shadow": f"${SHADOW[register]:03X}",
        "rgb": [int(v) for v in rgb] if rgb is not None else None,
        "atari": f"${code:02X}",
        "atari_value": int(code),
        "atari_rgb": [int(v) for v in palette[code]],
    }
    if note:
        e["note"] = note
    return e


def map_colours(colormap: Sequence[int], mode: str, palette_source: str = "pal") -> dict:
    """
    Maps the image palette to Atari colour registers for the given mode.

    Returns a JSON-friendly dict with the palette used and one entry per register.
    """
    spec = get_mode_spec(mode)
    palette = load_palette(palette_source)
    rgb = np.asarray(colormap[: spec.palette_size * 3], dtype=int).reshape(spec.palette_size, 3)
    regs: List[dict] = []

    if spec.palette_size == 4:
        names = ["COLBK", "COLPF0", "COLPF1", "COLPF2"]
        codes = [nearest_colour(c, palette) for c in rgb]
        for i in range(3):
            regs.append(_entry(i, names[i], rgb[i], codes[i], palette))
        if spec.supports_pf3_banking:
            # Strict banking: pixel value 3 is PF3 in codes 128..255; in codes 0..127 the
            # simulator draws it like value 2, so PF2 takes colour 2 and PF3 colour 3.
            regs.append(_entry(2, "COLPF2", rgb[2], codes[2], palette,
                               "bits 11 in screen codes 0..127 (drawn like colour 2)"))
            regs.append(_entry(3, "COLPF3", rgb[3], codes[3], palette, "bits 11 in screen codes 128..255"))
        else:
            regs.append(_entry(3, "COLPF2", rgb[3], codes[3], palette,
                               "bits 11; COLPF3 is used instead in screen codes 128..255"))
    else:
        # ANTIC 2: background = COLPF2; pixels have COLPF2's hue and COLPF1's luminance.
        bg = nearest_colour(rgb[0], palette)
        hue = bg & 0xF0
        fg_full = nearest_colour(rgb[1], palette, [hue | lum for lum in range(0, 16, 2)])
        regs.append(_entry(0, "COLPF2", rgb[0], bg, palette, "background"))
        regs.append(_entry(1, "COLPF1", rgb[1], fg_full & 0x0F, palette,
                           f"pixel luminance only; pixels show hue of COLPF2 (as ${fg_full:02X})"))
        regs.append(_entry(None, "COLBK", None, bg, palette, "border, same as background"))

    return {
        "palette": palette_source if palette_source.lower() in _HUE_MODELS else os.path.basename(palette_source),
        "registers": regs,
    }


def colours_asm(mapping: dict, mode: str) -> str:
    """MADS source that sets the colour shadow registers."""
    lines = [
        f"; Atari colour registers for mode {mode} (palette: {mapping['palette']}, nearest match)",
        "; Equates, then code that stores them in the OS shadow registers.",
        "",
    ]
    for r in mapping["registers"]:
        src = f"rgb({','.join(map(str, r['rgb']))})" if r["rgb"] else "-"
        note = f" ; {r['note']}" if r.get("note") else ""
        idx = r['index'] if r['index'] is not None else '-'
        lines.append(f"C_{r['register']:<7}= {r['atari']}   ; index {idx} {src}{note}")
    lines += ["", "set_colors"]
    for r in mapping["registers"]:
        lines.append(f"        lda #C_{r['register']}")
        lines.append(f"        sta {r['shadow']}        ; {r['register']}")
    lines.append("        rts")
    return "\n".join(lines) + "\n"
