"""
Charsets per screen or per group of screens.

A game with many screens rarely needs one charset for all of them: ANTIC can switch
charsets between screens (and even mid-screen via CHBASE in a display list interrupt).
Giving each screen, or each group of similar screens, its own charset multiplies the
number of available glyphs at a cost of 1 KB (128 glyphs) or 2 KB (256) per charset.

Grouping options:
  * per screen   - one charset per image.
  * auto N       - N groups, found by repeatedly merging the two groups whose shared
                   charset loses the least quality (agglomerative clustering, using a
                   fast K-Means fit to score each candidate merge).
  * group file   - groups given by hand, one per line: `name: a.png b.png ...`.
"""
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from blocks import split_to_blocks
from fit import fit_charset, total_error
from metrics import DistanceMetric

Group = Tuple[str, List[int]]  # (group name, image indices)


def per_image_groups(filenames: Sequence[str]) -> List[Group]:
    import os
    return [(os.path.splitext(name)[0], [i]) for i, name in enumerate(filenames)]


def parse_group_file(path: str, filenames: Sequence[str]) -> List[Group]:
    """
    Parses a group file. Each non-empty line not starting with '#' reads
    `group_name: image1.png image2.png ...`. Every image must be in exactly one group.
    """
    index = {name: i for i, name in enumerate(filenames)}
    groups: List[Group] = []
    seen: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"{path}:{line_no}: expected 'group_name: file1.png file2.png'.")
            name, files = line.split(":", 1)
            name = name.strip()
            if not name or any(c in name for c in "/\\"):
                raise ValueError(f"{path}:{line_no}: invalid group name '{name}'.")
            members = []
            for file in files.split():
                if file not in index:
                    raise ValueError(f"{path}:{line_no}: image '{file}' is not in the dataset.")
                if file in seen:
                    raise ValueError(f"{path}:{line_no}: image '{file}' is already in group '{seen[file]}'.")
                seen[file] = name
                members.append(index[file])
            if not members:
                raise ValueError(f"{path}:{line_no}: group '{name}' has no images.")
            groups.append((name, members))
    missing = [f for f in filenames if f not in seen]
    if missing:
        raise ValueError(f"Images not assigned to any group: {', '.join(missing)}")
    return groups


def auto_groups(
    image_blocks: Sequence[np.ndarray],
    num_groups: int,
    num_glyphs: int,
    metric: DistanceMetric,
    fixed_glyphs: Optional[np.ndarray] = None,
    log: Optional[Callable[[str], None]] = None,
    glyph_grid=None,
) -> List[List[int]]:
    """
    Agglomerative grouping. Starts with one group per image and repeatedly merges the
    pair whose shared charset increases the total error the least, until num_groups
    remain. Each candidate is scored with a quick K-Means fit (no refinement).
    """
    say = log or (lambda *_: None)
    n = len(image_blocks)
    if num_groups >= n:
        return [[i] for i in range(n)]
    if num_groups < 1:
        raise ValueError("Number of groups must be at least 1.")

    def cost(members: Tuple[int, ...]) -> float:
        blocks = np.vstack([image_blocks[i] for i in members])
        state = np.random.get_state()
        np.random.seed(12345)  # same seed for every candidate keeps the scores comparable
        glyphs, _ = fit_charset(blocks, metric, num_glyphs, algorithm="kmeans", max_iters=30,
                                fixed_glyphs=fixed_glyphs, glyph_grid=glyph_grid)
        np.random.set_state(state)
        centroids = np.array([g.bitmap for g in glyphs], dtype=np.uint8)
        return total_error(blocks, centroids, metric)

    cache: Dict[Tuple[int, ...], float] = {}

    def cached(members: Sequence[int]) -> float:
        key = tuple(sorted(members))
        if key not in cache:
            cache[key] = cost(key)
        return cache[key]

    groups: List[List[int]] = [[i] for i in range(n)]
    while len(groups) > num_groups:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                merged = groups[a] + groups[b]
                increase = cached(merged) - cached(groups[a]) - cached(groups[b])
                if best is None or increase < best[0]:
                    best = (increase, a, b)
        _, a, b = best
        say(f"  merging groups {groups[a]} + {groups[b]} ({len(groups) - 1} groups left)")
        groups[a] = sorted(groups[a] + groups[b])
        del groups[b]
    return sorted(groups)


def image_blocks_of(dataset) -> List[np.ndarray]:
    return [split_to_blocks(img, block_width=dataset.block_width) for img in dataset.images]


def resolve_groups(
    dataset,
    metric: DistanceMetric,
    num_glyphs: int,
    groups: Optional[int] = None,
    group_file: Optional[str] = None,
    fixed_glyphs: Optional[np.ndarray] = None,
    log: Optional[Callable[[str], None]] = None,
    glyph_grid=None,
) -> List[Group]:
    """groups=None or 0 -> one per image; N -> auto grouping; group_file wins if given."""
    if group_file:
        return parse_group_file(group_file, dataset.filenames)
    if not groups or groups >= len(dataset.images):
        return per_image_groups(dataset.filenames)
    found = auto_groups(image_blocks_of(dataset), groups, num_glyphs, metric, fixed_glyphs, log, glyph_grid)
    return [(f"group{k + 1:02d}", members) for k, members in enumerate(found)]
