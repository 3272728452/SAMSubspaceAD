"""Mutual-nearest part correspondences and conflict-free clique grouping."""

from itertools import combinations

import numpy as np
from PIL import Image


def rotate_labels(labels: np.ndarray, angles) -> np.ndarray:
    """Match torchvision's PIL nearest-neighbour rotation; ignore padded corners."""
    grid = Image.fromarray(np.asarray(labels, dtype=np.int32))
    return np.stack(
        [
            np.asarray(
                grid.rotate(float(a), resample=Image.Resampling.NEAREST, fillcolor=-1)
            )
            for a in angles
        ]
    )


def prototype(x, ids):
    keys, index = np.unique(ids.ravel()[ids.ravel() > 0], return_inverse=True)

    def unit(f):
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)

    tokens = unit(x.reshape(ids.size, -1)[ids.ravel() > 0])
    sums = np.zeros((len(keys), tokens.shape[1]), dtype=np.float32)
    np.add.at(sums, index.ravel(), tokens)
    return keys, unit(sums)


def links(mat):
    """Require mutual first choices, similarity >= .80 and margin >= .03 at both endpoints."""
    if not mat.size:
        return []
    n, d = mat.shape
    out = []
    for i, j in enumerate(mat.argmax(1)):
        z = mat[i, j]
        if z < 0.80 or mat[:, j].argmax() != i:
            continue
        if d > 1 and z - np.partition(mat[i], -2)[-2] < 0.03:
            continue
        if n > 1 and z - np.partition(mat[:, j], -2)[-2] < 0.03:
            continue
        out.append((float(z), i, int(j)))
    return out


def align(images, labels):
    """Group positive regions across normal supports. Preserve -1 and 0."""
    encoded = [prototype(x, y) for x, y in zip(images, labels)]
    nodes = [(i, r) for i, (keys, _) in enumerate(encoded) for r in range(len(keys))]
    components = {n: (n,) for n in nodes}
    edges = {}
    for i, j in combinations(range(len(images)), 2):
        for z, r, t in links(encoded[i][1] @ encoded[j][1].T):
            edges[(i, r), (j, t)] = z
    for (u, v), _ in sorted(edges.items(), key=lambda e: (-e[1], e[0])):
        a, b = components[u], components[v]
        if {x[0] for x in a} & {x[0] for x in b}:
            continue
        if not all((min(x, y), max(x, y)) in edges for x in a for y in b):
            continue
        merged = tuple(sorted(a + b))
        for x in merged:
            components[x] = merged
    groups = sorted(set(components.values()))
    assert sorted(n for g in groups for n in g) == nodes
    assert all(len(g) == len(set(x[0] for x in g)) for g in groups)

    aligned = np.stack(labels).astype(np.int32)
    rows = []
    for gid, cluster in enumerate(groups, 1):
        for slot, index in cluster:
            raw = int(encoded[slot][0][index])
            aligned[slot][labels[slot] == raw] = gid
            rows.append(
                dict(slot=slot, original_id=raw, group=gid, instances=len(cluster))
            )
    return aligned, rows


def indices(views):
    """Return flattened native patch indices in each augmented view. Padding maps to -1."""
    return [
        np.concatenate(
            [
                rotate_labels(
                    np.arange(1024, dtype=np.int32).reshape(32, 32) + 1024 * i, pair[t]
                ).reshape(-1)
                for i, pair in enumerate(views)
            ]
        )
        for t in (0, 1)
    ]


def lift(groups, idx):
    lut = np.r_[groups.ravel(), -2]
    return [lut[v] for v in idx]
