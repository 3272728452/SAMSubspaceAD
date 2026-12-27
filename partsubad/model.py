"""Two-pass global PCA, adaptive part PCA, and shared-anchor joint retrieval."""

import numpy as np
import torch
import torch.nn.functional as F

from .budget import plans_for
from .grouping import align, indices, lift
from .protocol import DIM


def baseline(q, first, second):
    """SubspaceAD two-pass global PCA at 99% EV, including rotation corners."""
    rows = sum(len(x) for x in first)
    mu = sum(x.double().sum(0) for x in first) / rows
    cov = torch.zeros((DIM, DIM), device=q.device, dtype=torch.float64)
    for x in second:
        z = x.double() - mu
        cov += z.T @ z
    cov /= rows - 1
    e, u = torch.linalg.eigh(cov)
    order = torch.argsort(e, descending=True)
    e = e[order]
    rank = 1 + int(torch.searchsorted(e.cumsum(0) / e.sum(), 0.99))
    u = u[:, order][:, :rank].float().contiguous()
    mu = mu.float()
    residuals = []
    for chunk in q.split(16384):
        rec = ((chunk - mu) @ u) @ u.T + mu
        residuals.append((chunk - rec).square().sum(1))
    return torch.cat(residuals), rank


def residual(q, x, y, g, h):
    """Take the minimum over candidate part models. First pass centers and second pass scatter."""
    x, g = x[g != -2].double(), g[g != -2]
    y, h = y[h != -2].double(), h[h != -2]
    keys, inv = torch.unique(h, sorted=True, return_inverse=True)
    if not len(keys) or not torch.equal(keys, torch.unique(g)):
        raise ValueError("Incompatible groups between the two rotation passes.")
    centers = torch.stack([x[g == i].mean(0) for i in keys])
    means = torch.stack([y[h == i].mean(0) for i in keys])
    z = y - means[inv]
    W = z.T @ z / len(y)
    W = W / W.trace().clamp_min(1e-14)
    soft = hard = None
    for center, i in zip(centers, keys):
        local = z[h == i]
        L = local.T @ local
        L = L / L.trace().clamp_min(1e-14)
        alpha = len(local) / (len(local) + DIM)
        e, u = torch.linalg.eigh((1 - alpha) * W + alpha * L)
        e = e.flip(0).clamp_min(0)
        u = u.flip(1).float().contiguous()
        rank = 1 + int(torch.searchsorted(e.cumsum(0), 0.99 * e.sum()))
        tau = e[rank - 1].clamp_min(1e-16)
        weights = torch.stack(
            [
                (tau / (tau + e)).square(),
                (torch.arange(DIM, device=q.device) >= rank).double(),
            ],
            1,
        ).float()
        scores = torch.cat(
            [
                ((chunk - center.float()) @ u).square() @ weights
                for chunk in q.split(32768)
            ]
        )
        soft = scores[:, 0] if soft is None else torch.minimum(soft, scores[:, 0])
        hard = scores[:, 1] if hard is None else torch.minimum(hard, scores[:, 1])
    return soft, hard


def descriptors(x, valid=None):
    # A neighborhood never crosses from one rotated view to another.
    unit = F.normalize(x, dim=-1)
    value = unit if valid is None else unit * valid[:, None]
    value = value.view(-1, 32, 32, 768).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(value, 3, stride=1, padding=1, count_include_pad=False)
    ctx = F.normalize(pooled.permute(0, 2, 3, 1).reshape_as(x), dim=-1)
    return torch.cat([unit, ctx], dim=1)


def bank_step(qdesc, features, valid, prev):
    """Streaming exact argmax over all supports. FP16 search, FP32 reranking of the selected anchor."""
    bank = descriptors(features, valid)[valid]
    gallery = bank.half().T.contiguous()
    best_score, best_dist = [], []
    for chunk in qdesc.split(3072):
        score, index = (chunk.half() @ gallery).max(1)
        best_score.append(score)
        best_dist.append(0.5 * (chunk - bank[index]).square().sum(1))
    score, dist = torch.cat(best_score), torch.cat(best_dist)
    if prev is None:
        return score, dist
    take = score > prev[0]
    return torch.where(take, score, prev[0]), torch.where(take, dist, prev[1])


def to_grid(x):
    return x.reshape(-1, 32, 32).cpu().numpy()


@torch.no_grad()
def detect(category, seed, supports, labels, views, query, shots, mode):
    """Use only support images and unlabeled query patches. No evaluation labels enter here."""
    q = query.reshape(-1, DIM)
    qdesc = descriptors(q)
    best = None
    distances = {}
    first, second = zip(*supports)
    for i, x in enumerate(first):
        valid = indices([views[i]])[0] != -1
        best = bank_step(qdesc, x, torch.as_tensor(valid, device=q.device), best)
        if i + 1 in shots:
            distances[i + 1] = best[1]
    del qdesc, best
    for k in shots:
        a, rank = baseline(q, first[:k], second[:k])
        x, y = torch.cat(first[:k]), torch.cat(second[:k])
        masks, groups = align([t[:1024].cpu().numpy() for t in first[:k]], labels[:k])
        idx = indices(views[:k])

        def rotate(m):
            return [torch.as_tensor(v, device=q.device) for v in lift(m, idx)]

        g, h = rotate(masks)
        flags = [bool((v == -1).any()) for v in labels[:k]]
        if len(set(flags)) != 1:
            raise ValueError(
                "Inconsistent support background flags. Check SAM version and support masks."
            )
        p, _ = residual(q, x, y, g, h)
        d = distances[k]
        pj = torch.sqrt(p * d)
        grids = {"A": to_grid(a), "PJB": to_grid(pj)}
        detail = []
        if mode != "benchmark":
            aj = torch.sqrt(a * d)
            grids.update(
                AB=grids["A"],
                AJ=to_grid(aj),
                AJB=to_grid(aj),
                P=to_grid(p),
                PB=to_grid(p),
                PJ=grids["PJB"],
            )
            gg, hh = [torch.where(v == -2, -2, 1) for v in (g, h)]
            soft, hard = residual(q, x, y, gg, hh)
            merged, _ = (
                residual(q, x, y, *[torch.where(v > 0, 1, v) for v in (g, h)])
                if (np.unique(masks[masks > 0]).size > 1)
                else (p, None)
            )
            for name, v in [("SJB", soft), ("HJB", hard), ("MJB", merged)]:
                grids[name] = to_grid(torch.sqrt(v * d))
        if mode == "full" and k > 1:
            plans, detail = plans_for(category, seed, k, masks, idx)
            reused = {masks.tobytes(): grids["PJB"]}
            for key, mask in plans.items():
                token = mask.tobytes()
                if token not in reused:
                    alt, _ = residual(q, x, y, *rotate(mask))
                    reused[token] = to_grid(torch.sqrt(alt * d))
                grids[key + "JB"] = reused[token]
        counts = []
        for j in np.unique(masks):
            n = (masks == j).sum((1, 2))
            rows = int((h == j).sum())
            counts.append(
                [
                    category,
                    seed,
                    k,
                    j,
                    int((n > 0).sum()),
                    n.sum(),
                    n[0],
                    int((g == j).sum()),
                    rows,
                    rows / (rows + DIM),
                ]
            )
        yield k, grids, flags[0], groups, counts, detail, rank
