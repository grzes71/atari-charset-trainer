from dataclasses import dataclass


@dataclass(frozen=True)
class VideoModeSpec:
    name: str
    display_name: str
    block_width: int
    palette_size: int
    bits_per_pixel: int


_MODE_SPECS = {
    "antic45": VideoModeSpec(
        name="antic45",
        display_name="Atari ANTIC 4/5",
        block_width=4,
        palette_size=4,
        bits_per_pixel=2,
    ),
    "antic2": VideoModeSpec(
        name="antic2",
        display_name="Atari ANTIC 2 (Graphics 0)",
        block_width=8,
        palette_size=2,
        bits_per_pixel=1,
    ),
}


def get_mode_spec(mode: str) -> VideoModeSpec:
    try:
        return _MODE_SPECS[mode]
    except KeyError as exc:
        available = ", ".join(sorted(_MODE_SPECS.keys()))
        raise ValueError(f"Unsupported mode '{mode}'. Available modes: {available}") from exc
