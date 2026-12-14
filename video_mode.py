from dataclasses import dataclass


@dataclass(frozen=True)
class VideoModeSpec:
    name: str
    display_name: str
    block_width: int
    palette_size: int
    bits_per_pixel: int
    supports_pf3_banking: bool = False
    max_unique_glyphs: int = 256
    pixel_aspect: float = 1.0  # on-screen pixel width / height


_MODE_SPECS = {
    "antic45": VideoModeSpec(
        name="antic45",
        display_name="Atari ANTIC 4/5",
        block_width=4,
        palette_size=4,
        bits_per_pixel=2,
        supports_pf3_banking=False,
        max_unique_glyphs=256,
        pixel_aspect=2.0,
    ),
    "antic45_strict": VideoModeSpec(
        name="antic45_strict",
        display_name="Atari ANTIC 4/5 (strict PF3 banking)",
        block_width=4,
        palette_size=4,
        bits_per_pixel=2,
        supports_pf3_banking=True,
        max_unique_glyphs=128,
        pixel_aspect=2.0,
    ),
    "antic2": VideoModeSpec(
        name="antic2",
        display_name="Atari ANTIC 2 (Graphics 0)",
        block_width=8,
        palette_size=2,
        bits_per_pixel=1,
        supports_pf3_banking=False,
        max_unique_glyphs=256,
    ),
}


def get_mode_spec(mode: str) -> VideoModeSpec:
    try:
        return _MODE_SPECS[mode]
    except KeyError as exc:
        available = ", ".join(sorted(_MODE_SPECS.keys()))
        raise ValueError(f"Unsupported mode '{mode}'. Available modes: {available}") from exc
