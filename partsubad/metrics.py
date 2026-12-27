"""Full-resolution evaluation. Test masks are used only in this module."""

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .protocol import tests


def foreground_distance(background: np.ndarray) -> np.ndarray:
    """Euclidean distance in output pixels to the nearest retained pixel."""
    if background.ndim != 2 or background.dtype != bool:
        raise ValueError("Expected a two-dimensional boolean background mask")
    if background.all():
        return np.full(background.shape, np.inf, dtype=np.float32)
    if not background.any():
        return np.zeros(background.shape, dtype=np.float32)
    return cv2.distanceTransform(
        background.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )


def outside_margin(background: np.ndarray, pixels: int) -> np.ndarray:
    """Only remove background farther than pixels from predicted foreground."""
    if pixels < 0:
        raise ValueError("The margin cannot be negative")
    return background if pixels == 0 else foreground_distance(background) > pixels


def heatmap(grid, background=None, size=512):
    """Suppress SAM background pixels last, including any interpolation/blur spill."""
    resized = cv2.resize(
        np.asarray(grid, np.float32), (size, size), interpolation=cv2.INTER_LINEAR
    )
    result = cv2.GaussianBlur(resized, (3, 3), 4.0)
    if background is not None:
        if background.shape != result.shape or background.dtype != bool:
            raise ValueError("background must be a boolean array on the output grid")
        result[background] = 0.0
    return result


METRICS = ["I_AUROC", "I_AP", "P_AUROC", "AU_PRO", "TPR_at_10FPR", "FPR_at_95TPR"]


def truth(root, c):
    paths = tests(root, c)
    gt = np.zeros((len(paths), 512, 512), bool)
    weights = []
    num_components = 0
    for i, p in enumerate(paths):
        if p.parent.name == "good":
            continue
        label = root / c / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
        with Image.open(label) as src:
            gt[i] = (
                np.asarray(
                    src.convert("L").resize((512, 512), Image.Resampling.NEAREST)
                )
                > 0
            )
        n, ids = cv2.connectedComponents(gt[i].astype(np.uint8), connectivity=8)
        assert n > 1
        weights.append(1.0 / np.bincount(ids.ravel())[ids[gt[i]]])
        num_components += n - 1
    return (
        paths,
        np.array([p.parent.name != "good" for p in paths]),
        gt,
        np.concatenate(weights) / num_components,
    )


class Measures:
    """Calculate pixel AUROC by ranks and AU-PRO by component-weighted quantiles."""

    def __init__(self, root, c):
        paths, self.y, self.gt, self.weights = truth(root, c)
        self.names = [p.relative_to(root).as_posix() for p in paths]
        self.pos = torch.from_numpy(np.flatnonzero(self.gt)).cuda()
        self.n = int((~self.gt).sum())
        self.thresholds = torch.from_numpy(
            np.floor((1 - np.linspace(0.0, 0.30, 301)[1:]) * (self.n - 1)).astype(
                np.int64
            )
        ).cuda()
        self.maps = np.empty(self.gt.shape, np.float32)

    def metrics(self, maps):
        flat = maps.flatten(1)
        pred = flat.topk(2621, 1, sorted=False).values.mean(1).cpu().numpy()
        f, t, _ = roc_curve(self.y, pred, drop_intermediate=False)
        pos = maps.ravel()[self.pos]
        neg = maps.flatten().clone()
        neg[self.pos] = torch.inf
        neg = neg.sort().values[: self.n]
        below = torch.searchsorted(neg, pos)
        above = torch.searchsorted(neg, pos, right=True)
        pixel = (below.sum() + above.sum()).item() / (2 * self.n * len(pos))
        thresh = neg[self.thresholds]
        fprs = np.r_[
            0.0, (self.n - torch.searchsorted(neg, thresh).cpu().numpy()) / self.n
        ]
        idx = torch.searchsorted(-thresh, -pos).cpu().numpy()
        pro = np.r_[
            0.0, np.bincount(idx, weights=self.weights, minlength=301)[:300].cumsum()
        ]
        j = np.searchsorted(fprs, 0.3, side="right")
        area = (
            np.trapz(np.r_[pro[:j], np.interp(0.3, fprs, pro)], np.r_[fprs[:j], 0.3])
            / 0.3
        )
        metrics = [
            roc_auc_score(self.y, pred),
            average_precision_score(self.y, pred),
            pixel,
            area,
            t[f <= 0.1].max(),
            f[t >= 0.95].min(),
        ]
        assert (
            np.isfinite(metrics).all()
            and min(metrics) >= 0
            and max(metrics) < 1.0000001
        )
        return pred, np.clip(metrics, 0, 1)

    def evaluate(self, grids, gate, enabled):
        for name, grid in grids.items():
            for i, z in enumerate(grid):
                self.maps[i] = heatmap(z)
            maps = torch.from_numpy(self.maps).cuda()
            if enabled and name.endswith("B"):
                maps.masked_fill_(gate, 0.0)
            pred, vals = self.metrics(maps)
            yield name, pred, vals
            del maps
