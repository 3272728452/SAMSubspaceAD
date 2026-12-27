"""MVTec AD selection and the exact two-pass augmentation schedule."""

import random
from pathlib import Path

import numpy as np
import torch

CATEGORIES = tuple(
    "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
)
SEEDS = tuple(range(42, 47))
SHOTS = (1, 2, 4)
DIM = 768
# Standard split sizes let a one-category run consume the same random draws as a full run.
TRAIN_COUNTS = dict(
    zip(
        CATEGORIES,
        (209, 224, 219, 280, 264, 391, 245, 220, 267, 320, 230, 60, 213, 247, 240),
    )
)
TEST_COUNTS = dict(
    zip(
        CATEGORIES,
        (83, 150, 132, 117, 78, 110, 124, 115, 167, 160, 117, 42, 100, 79, 151),
    )
)


def supports(root: Path, seed: int, categories=CATEGORIES):
    # One stream per seed. Advance it even when the category is not requested.
    rng = random.Random(seed)
    result = {}
    for name in CATEGORIES:
        if name not in categories:
            rng.shuffle(list(range(TRAIN_COUNTS[name])))
            continue
        directory = root / name / "train" / "good"
        files = sorted(directory.glob("*.png"))
        if len(files) != TRAIN_COUNTS[name]:
            raise FileNotFoundError(
                f"Expected {TRAIN_COUNTS[name]} training PNGs in {directory}, found {len(files)}"
            )
        rng.shuffle(files)
        result[name] = files[:4]
    return result


def tests(root: Path, name: str):
    paths = sorted((root / name / "test").glob("*/*.png"))
    if len(paths) != TEST_COUNTS[name]:
        raise ValueError(
            f"Expected {TEST_COUNTS[name]} tests in {root / name}, found {len(paths)}"
        )
    if not any(p.parent.name == "good" for p in paths) or not any(
        p.parent.name != "good" for p in paths
    ):
        raise FileNotFoundError(f"Missing good or defective test PNGs for {name}")
    return paths


def angles(name: str, seed: int, slot: int):
    """Generate two independent sets of rotations. The leading zero is the native view."""
    if name == "transistor":
        return np.zeros((2, 1))
    idx = CATEGORIES.index(name)
    if slot == 0:
        # Recreate the initial PyTorch RNG state from the historical 1-shot extractor.
        idx -= int(idx > CATEGORIES.index("transistor"))
        gen = torch.Generator().manual_seed(seed)
        torch.rand(768 + 60 * idx, generator=gen)
    else:
        gen = torch.Generator().manual_seed(seed * 10000 + idx * 10 + slot)
    return np.c_[
        np.zeros(2), torch.empty((2, 30)).uniform_(0, 345, generator=gen).numpy()
    ]


def save_npz(file, **arrays):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    with tmp.open("wb") as h:
        np.savez_compressed(h, **arrays)
    tmp.replace(file)
