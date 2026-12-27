"""Frozen 512-pixel SAM region protocol used in the normal-support mask audit."""

import cv2
import numpy as np


def reprompt(predictor, rgb, masks):
    """At most three rounds of new positive prompts in large remaining gaps."""
    additions = []
    used = masks.any(axis=0)
    for _ in range(3):
        if used.mean() > 0.995:
            break
        before = used.sum()
        trial = cv2.distanceTransform(
            np.pad((~used).astype(np.uint8), 1), cv2.DIST_L2, 5
        )[1:-1, 1:-1].copy()
        negative = None
        if used.any():
            known = cv2.distanceTransform(used.astype(np.uint8), cv2.DIST_L2, 5)
            row, col = np.unravel_index(known.argmax(), known.shape)
            negative = [col, row]
        for _ in range(8):
            y, x = np.unravel_index(trial.argmax(), trial.shape)
            if trial[y, x] < 5:
                break
            cv2.circle(trial, (int(x), int(y)), max(32, int(trial[y, x])), 0, -1)
            if used[y, x]:
                continue
            points, labels = [[x, y]], [1]
            if negative is not None:
                points.append(negative)
                labels.append(0)
            proposals, conf, _ = predictor.predict(
                point_coords=np.array(points),
                point_labels=np.array(labels),
                multimask_output=True,
            )
            for i in np.argsort(-conf):
                if conf[i] < 0.75:
                    continue
                fresh = proposals[i] & ~used
                area = fresh.sum()
                if fresh[y, x] and area >= 256 and area >= 0.6 * proposals[i].sum():
                    additions.append(fresh)
                    used |= fresh
                    break
        if before == used.sum():
            break
    extra = np.asarray(additions, bool).reshape(-1, *rgb.shape[:2])
    return np.concatenate([masks, extra])


def pixel(masks, minimum=1):
    """A smaller mask takes precedence at pixels of overlap. Zero is unassigned."""
    labels = np.zeros(masks.shape[1:], np.int32)
    areas = masks.sum((1, 2))
    for i in np.argsort(-areas, kind="stable"):
        if areas[i] >= minimum:
            labels[masks[i]] = i + 1
    return labels


def reduce_ids(masks, background):
    """Project to ViT-B/16. Positive IDs are parts, -1 is background and 0 is the unassigned group."""
    raw = pixel(masks, minimum=80)
    raw[background] = -1
    tiles = raw.reshape(32, 16, 32, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    candidate = np.partition(tiles, 128, axis=1)[:, 128].copy()
    candidate[(tiles == candidate[:, None]).sum(1) <= 128] = 0
    values, counts = np.unique(candidate, return_counts=True)
    candidate[np.isin(candidate, values[(values > 0) & (counts < 8)])] = 0
    return candidate.reshape(32, 32)


def _grabcut(rgb, bg, sim, lab):
    mask = np.where(bg, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    mask[sim > 0.66] = cv2.GC_BGD
    mask[(sim < 0.32) & ~bg] = cv2.GC_FGD
    mask[(sim < 0.46) & bg] = cv2.GC_PR_FGD
    mask[(sim > 0.55) & (lab == 0)] = cv2.GC_PR_BGD
    mask[250:262, 250:262] = cv2.GC_FGD
    if not (mask == cv2.GC_BGD).any():
        return bg
    cv2.setRNGSeed(42)
    cv2.grabCut(
        rgb, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK
    )
    return (mask % 2) == 0


def hybrid(rgb, bg, center, sim, lab):
    """Select multiple background components, splitting mixed ones at colour edges."""
    if center >= 0.55:
        return np.zeros_like(bg)
    out, mixed = bg.copy(), np.zeros_like(bg)
    for i in np.unique(lab):
        if i == 0:
            continue
        m = lab == i
        if m.sum() < 80:
            continue
        lo, mid, hi = np.percentile(sim[m], [25, 50, 75])
        if hi - lo > 0.30:
            mixed |= m
        if m.mean() < 0.02 and lo > 0.35 and not m[256, 256]:
            out[m] = True
        if mid >= 0.55 and (
            m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any()
        ):
            out[m] = True
    if mixed.any():
        refined = _grabcut(rgb, bg, sim, lab)
        change = mixed | (lab == 0)
        out[change] = refined[change]
    if out.mean() > 0.1 and not out[256, 256]:
        near = cv2.morphologyEx(
            (~out).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        _, cc = cv2.connectedComponents(near)
        obj = cc == cc[256, 256]
        if obj.mean() > 0.025:
            out = ~obj
    return out
