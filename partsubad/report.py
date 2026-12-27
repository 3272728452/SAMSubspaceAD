"""Rebuild tables from completed fits and verify image rankings before reporting."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

M = ["I_AUROC", "I_AP", "P_AUROC", "AU_PRO", "TPR_at_10FPR", "FPR_at_95TPR"]
INDEX = ["shot", "seed", "category"]
KEYS = INDEX + ["arm"]

MAIN = ["A", "AB", "AJ", "AJB", "P", "PB", "PJ", "PJB", "HJB", "SJB", "MJB"]
DOSE = ["IJB"] + [f"{v}{j}JB" for v in "CL" for j in range(3)]
SCENARIOS = {
    "PCA": ("PJB", "AJB"),
    "matching": ("PJB", "PB"),
    "background": ("PJB", "PJ"),
    "PCA_alone": ("P", "A"),
    "PCA_bg_only": ("PB", "AB"),
    "PCA_joint_only": ("PJ", "AJ"),
    "valid_centering": ("HJB", "AJB"),
    "soft": ("SJB", "HJB"),
    "object_vs_context": ("MJB", "SJB"),
    "fine_parts": ("PJB", "MJB"),
    "parts_vs_global_soft": ("PJB", "SJB"),
    "total": ("PJB", "A"),
}


def attribution(f, dose, write):
    vals = {k: g.set_index(INDEX)[M].sort_index() * 100 for k, g in f.groupby("arm")}
    effects = {n: vals[u] - vals[v] for n, (u, v) in SCENARIOS.items()}
    # For every order of switching on reconstruction, retrieval, and masking,
    # record the increments and then average across all six possible orders.
    shap = {x: 0 for x in "PJB"}

    def key(enabled):
        return (
            ("P" if "P" in enabled else "A")
            + ("J" if "J" in enabled else "")
            + ("B" if "B" in enabled else "")
        )

    for perm in permutations("PJB"):
        for i, x in enumerate(perm):
            shap[x] += (vals[key(perm[: i + 1])] - vals[key(perm[:i])]) / 6
    np.testing.assert_allclose(sum(shap.values()), effects["total"], atol=1e-10)
    np.testing.assert_allclose(
        sum(
            effects[n]
            for n in ["valid_centering", "soft", "object_vs_context", "fine_parts"]
        ),
        effects["PCA"],
        atol=1e-10,
    )
    for name, x in zip(["PCA", "matching", "background"], "PJB"):
        effects["shap_" + name] = shap[x]
    if dose:
        active = vals["PJB"].loc[vals["IJB"].index]
        effects["cross_image"] = active - vals["IJB"]
        for stem, name in [("C", "more_patches"), ("L", "more_small_patches")]:
            trials = [active - vals[f"{stem}{r}JB"] for r in range(3)]
            effects[name] = sum(trials) / 3
            for r in range(3):
                effects[f"{name}_{r}"] = trials[r]
    all_e = pd.concat(
        [v.reset_index().assign(contrast=k) for k, v in effects.items()],
        ignore_index=True,
    )
    seed = all_e.groupby(["contrast", "shot", "seed"])[M].mean().reset_index()
    cat = all_e.groupby(["contrast", "shot", "category"])[M].mean().reset_index()
    rows = []
    changes = []
    for (name, k), sub in seed.groupby(["contrast", "shot"]):
        for metric in M:
            z = sub.set_index("seed")[metric]
            cc = cat[(cat.shot == k) & (cat.contrast == name)][metric]
            rows.append(
                [
                    name,
                    k,
                    metric,
                    z.mean(),
                    z.std(),
                    z.min(),
                    z.max(),
                    (z > 1e-7).sum(),
                    (cc > 1e-7).sum(),
                    (cc < -1e-7).sum(),
                ]
            )
            if k > 1 and 1 in effects[name].index.get_level_values(0):
                first = seed[(seed.contrast == name) & (seed.shot == 1)].set_index(
                    "seed"
                )[metric]
                diff = z - first
                assert len(diff) == len(z)
                changes.append(
                    [
                        name,
                        k,
                        metric,
                        diff.mean(),
                        diff.std(),
                        diff.min(),
                        diff.max(),
                        (diff > 1e-7).sum(),
                        *diff.tolist(),
                    ]
                )
    summary = pd.DataFrame(
        rows,
        columns="contrast shot metric mean_pp seed_sd min_pp max_pp seeds_positive categories_positive categories_negative".split(),
    )
    trend = pd.DataFrame(
        changes,
        columns="contrast shot metric delta_from_one_pp seed_sd min_pp max_pp seeds_positive".split()
        + [f"seed{i}" for i in sorted(f.seed.unique())],
    )
    for key, g in [
        ("effects", summary),
        ("effects_per_seed", seed),
        ("effects_per_category", cat),
        ("effects_raw", all_e),
        ("interaction_vs_1shot", trend),
    ]:
        write(g, key)
    for name, sub in [
        (
            "arm_means",
            f.groupby(["arm", "shot", "seed"])[M].mean().groupby(level=[0, 1]).mean(),
        ),
        ("arm_by_category", f.groupby(["arm", "shot", "category"])[M].mean()),
    ]:
        write(sub.reset_index(), name)
    print(
        summary.query('metric=="I_AUROC"')
        .pivot(index="contrast", columns="shot", values="mean_pp")
        .round(4)
        .to_string()
    )


def patches(dose, read, write, out):
    cnt = read("counts")
    write(cnt, "group_counts")
    fg = cnt[cnt.group > 0].copy()
    anchors = fg[fg.first_image_patches > 0].copy()
    assert anchors.groupby("shot").size().nunique() <= 1
    roll = []
    for name, z in [
        ("all", fg),
        ("first_image", anchors),
        ("small_at_first", anchors[anchors.first_image_patches <= 32]),
    ]:
        for k, a in z.groupby("shot"):
            roll.append(
                [
                    name,
                    k,
                    len(a),
                    (a.instances >= 2).sum(),
                    a.native_patches.median(),
                    a.effective_rows.median(),
                    a.alpha.median(),
                    a.instances.mean(),
                ]
            )
    write(
        pd.DataFrame(
            roll,
            columns="subset shot groups multi median_native median_rows median_alpha mean_instances".split(),
        ),
        "patch_counts",
    )
    if dose:
        b = read("budget")
        write(b, "patch_budgets")
        assert (b.native_kept >= b.instances).all() and (
            b.native_kept <= b.native_all
        ).all()
        np.testing.assert_array_equal(
            np.floor(b.native_all / b.instances + 0.5), b.native_kept
        )
        singles = b[b.instances == 1]
        assert (singles.native_all == singles.native_kept).all()
        actual = (
            b[b["repeat"] == 0]
            .groupby(INDEX)
            .agg(
                matched=("instances", lambda x: (x > 1).any()),
                small=("small_matched", "any"),
            )
            .reset_index()
        )
        df = pd.read_csv(out / "effects_raw.csv").merge(actual, on=INDEX, how="left")
        rows = []
        for contrast, col in [
            ("more_patches", "matched"),
            ("more_small_patches", "small"),
            ("cross_image", "matched"),
        ]:
            z = df[df.contrast == contrast]
            assert (z[~z[col].eq(True)][M].abs() < 1e-7).all().all()
            for k, v in z[z[col].eq(True)].groupby("shot"):
                rows.append(
                    [contrast, k, len(v), v.category.nunique(), *v[M].mean().tolist()]
                )
        write(
            pd.DataFrame(
                rows, columns=["contrast", "shot", "active_pairs", "active_classes", *M]
            ),
            "affected_only",
        )


def summarize(out):
    cfg = json.loads((out / "run.json").read_text())

    def write(frame, name):
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")

    folders = [
        out / "fits" / f"{c}_{s}" for c in cfg["categories"] for s in cfg["seeds"]
    ]

    def read(name):
        return pd.concat(
            [pd.read_csv(f / (name + ".csv")) for f in folders], ignore_index=True
        )

    data = read("metrics")
    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate metric rows")
    for f in folders:
        scores = pd.read_csv(f / "scores.csv")
        rows = pd.read_csv(f / "metrics.csv")
        expected = set()
        for k in cfg["shots"]:
            arms = ["A", "PJB"] if cfg["mode"] == "benchmark" else MAIN
            if cfg["mode"] == "full" and k > 1:
                arms = arms + DOSE
            expected.update((k, arm) for arm in arms)
        assert set(zip(rows.shot, rows.arm)) == expected
        assert scores.path.is_unique and np.isfinite(rows[M]).all().all()
        for r in rows.itertuples():
            vals = scores[f"{r.arm}_{r.shot}"]
            np.testing.assert_allclose(
                [
                    roc_auc_score(scores.defect, vals),
                    average_precision_score(scores.defect, vals),
                ],
                [r.I_AUROC, r.I_AP],
                atol=1e-9,
                rtol=0,
            )
    write(data, "all_metrics")
    for name in ("counts", "groups"):
        write(read(name), name)
    seed = data.groupby(["shot", "arm", "seed"])[M].mean().reset_index()
    write(seed, "by_seed")
    write(data.groupby(["shot", "arm", "category"])[M].mean().reset_index(), "by_class")
    means = seed.groupby(["shot", "arm"])[M]
    summary = means.mean().join(means.std(ddof=1).add_suffix("_sd")).reset_index()
    write(summary, "summary")
    pair = (
        seed[seed.arm == "PJB"].set_index(["shot", "seed"])[M]
        - seed[seed.arm == "A"].set_index(["shot", "seed"])[M]
    )
    write((100 * pair).reset_index(), "paired_pp")
    if cfg["mode"] != "benchmark":
        dose = cfg["mode"] == "full" and max(cfg["shots"]) > 1
        attribution(data, dose, write)
        patches(dose, read, write, out)
    print(summary[["shot", "arm", *M]].round(6).to_string(index=False))
    print(f"Checked {len(data)} metric rows. Results in {out.resolve()}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    summarize(parser.parse_args().out)
