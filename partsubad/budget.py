"""Optional patch-count interventions for the published ablation design."""

import numpy as np

from .grouping import lift
from .protocol import CATEGORIES

SMALL = 32
REPS = 3


def sample_plan(c, s, k, groups, rep):
    # One instance's mean patch count per matched foreground group, apportioned
    # in proportion to the actual number of patches in each support. Min 1 per source.
    chosen = groups.copy()
    for gid in np.unique(groups[groups > 0]):
        loc = [np.flatnonzero(mask == gid) for mask in groups]
        n = np.asarray(list(map(len, loc)))
        m = np.sum(n > 0)
        if m < 2:
            continue
        budget = int(np.floor(n.sum() / m + 0.5))
        rng = np.random.default_rng(
            [45101, rep, s, sorted(CATEGORIES).index(c), k, int(gid)]
        )
        alloc = n // m
        # Minimum initial native size is 8, so all present images are retained.
        for i in np.argsort(-((n % m) + rng.random(k) * 0.001))[: budget - alloc.sum()]:
            alloc[i] += 1
        assert alloc.sum() == budget and np.all((alloc > 0) == (n > 0))
        for i, array in enumerate(loc):
            if len(array):
                remove = rng.permutation(array)[alloc[i] :]
                chosen[i, remove] = -2
        assert (chosen == gid).sum() == budget
    assert np.array_equal(chosen[groups <= 0], groups[groups <= 0])
    return chosen


def plans_for(c, s, k, aligned, idx):
    groups = aligned.reshape(k, 1024)
    labs = lift(groups, idx)
    # Do not merge the foreground across images. Shared W, background and U remain pooled.
    separate = groups.copy()
    step = int(max(1, groups.max())) + 1
    for i in range(k):
        separate[i, separate[i] > 0] += step * i
    plans = {"I": separate}
    detail = []
    small = []
    for gid in np.unique(groups[groups > 0]):
        n = (groups == gid).sum(1)
        m = int((n > 0).sum())
        if m >= 2 and n.sum() / m <= SMALL:
            small.append(int(gid))
    is_small = np.isin(groups, small)
    for rep in range(REPS):
        capped = sample_plan(c, s, k, groups, rep)
        plans[f"C{rep}"] = capped
        plans[f"L{rep}"] = np.where(is_small, capped, groups)
        second = lift(capped, idx)[1]
        for gid in np.unique(groups[groups > 0]):
            n = (groups == gid).sum(1)
            m = int((n > 0).sum())
            detail.append(
                [
                    c,
                    s,
                    k,
                    rep,
                    gid,
                    m,
                    int(n.sum()),
                    int((capped == gid).sum()),
                    int((labs[1] == gid).sum()),
                    int((second == gid).sum()),
                    gid in small,
                ]
            )
    return plans, detail
