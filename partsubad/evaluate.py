"""Evaluate PartSubAD and the paired SubspaceAD reference from a prepared cache."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .metrics import METRICS, Measures, outside_margin
from .model import detect
from .protocol import CATEGORIES, SEEDS, SHOTS, angles, save_npz, supports
from .report import summarize


def array(path, n):
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    if x.shape != (n, 1024, 768) or x.dtype != np.float32:
        raise ValueError(f"Unexpected feature shape or precision in {path}")
    return torch.from_numpy(x).cuda().reshape(-1, 768)


def references(folder, c, s, paths):
    bank = []
    labels = []
    views = []
    for slot, p in enumerate(paths):
        a = angles(c, s, slot)
        with np.load(folder / f"{s}_{slot}.npz") as z:
            if str(z["path"]) != p or not np.array_equal(z["angles"], a):
                raise ValueError(
                    "Cached support identities or rotations differ from this protocol."
                )
            labels.append(z["ids"])
        views.append(a)
        bank.append(
            tuple(
                array(folder / f"{s}_{slot}_{t}.npy", len(row))
                for t, row in enumerate(a)
            )
        )
    return bank, labels, views


def load_gate(folder, names):
    masks = []
    for i, p in enumerate(names):
        with np.load(folder / "background" / f"{i}.npz") as z:
            if str(z["path"]) != p:
                raise ValueError(f"Mask ordering mismatch for {p}")
            masks.append(
                outside_margin(np.unpackbits(z["bits"], axis=1).astype(bool), 64)
            )
    return torch.from_numpy(np.stack(masks)).cuda()


def save_csv(file, frame):
    tmp = file.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.12g")
    tmp.replace(file)


@torch.no_grad()
def run_one(args, c, s, paths, b, q, gate):
    dest = args.out / "fits" / f"{c}_{s}"
    dest.mkdir(exist_ok=True, parents=True)
    done = dest / "metrics.csv"
    if done.is_file():
        print(f"Kept {c} seed {s}", flush=True)
        return
    bank, labels, views = references(args.cache / c, c, s, paths)
    rows = []
    matched = []
    counts = []
    budgets = []
    grids_out = {}
    scores = pd.DataFrame({"path": b.names, "defect": b.y.astype(int)})
    for k, grids, bg, groups, stats, detail, rank in detect(
        c, s, bank, labels, views, q, args.shots, args.mode
    ):
        for a, pred, metrics in b.evaluate(grids, gate, bg):
            rows.append([c, s, k, a, *metrics])
            scores[f"{a}_{k}"] = pred
            if args.save_grids:
                grids_out[f"{a}_{k}"] = grids[a]
        counts.extend(stats)
        budgets.extend(detail)
        for group in groups:
            matched.append([c, s, k, paths[group["slot"]], *group.values()])
        print(
            f"{c} seed {s} shot {k} | A rank {rank} | background {bg} | {len(grids)} conditions",
            flush=True,
        )
    if args.save_grids:
        save_npz(dest / "grids.npz", paths=b.names, has_bg=bg, **grids_out)
    save_csv(dest / "scores.csv", scores)
    save_csv(
        dest / "groups.csv",
        pd.DataFrame(
            matched,
            columns="category seed shot path slot original_id group instances".split(),
        ),
    )
    save_csv(
        dest / "counts.csv",
        pd.DataFrame(
            counts,
            columns="category seed shot group instances native_patches first_image_patches first_rows effective_rows alpha".split(),
        ),
    )
    save_csv(
        dest / "budget.csv",
        pd.DataFrame(
            budgets,
            columns="category seed shot repeat group instances native_all native_kept effective_all effective_kept small_matched".split(),
        ),
    )
    save_csv(
        done, pd.DataFrame(rows, columns=["category", "seed", "shot", "arm", *METRICS])
    )


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an NVIDIA GPU are required.")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = {
        k: getattr(args, k)
        for k in ["mode", "categories", "seeds", "shots", "save_grids"]
    }
    cfg = json.loads(json.dumps(cfg))
    refs = {s: supports(args.data, s, args.categories) for s in args.seeds}
    cfg["protocol"] = json.loads((args.cache / "protocol.json").read_text())
    cfg["python"] = platform.python_version()
    cfg["versions"] = {
        name: version(name)
        for name in [
            "torch",
            "torchvision",
            "scikit-learn",
            "numpy",
            "pandas",
            "transformers",
            "opencv-python",
            "Pillow",
            "segment-anything",
        ]
    }
    cfg["gpu"] = torch.cuda.get_device_name()
    cfg["selection"] = {
        f"{c}_{s}": [
            p.relative_to(args.data).as_posix() for p in refs[s][c][: max(args.shots)]
        ]
        for s in args.seeds
        for c in args.categories
    }
    info = args.out / "run.json"
    if info.exists() and json.loads(info.read_text()) != cfg:
        raise ValueError(
            "Configuration differs from the saved run. Pick a different --out."
        )
    if not info.exists() and (args.out / "fits").exists():
        raise ValueError(
            "Missing manifest in existing output directory. Pick a new --out."
        )
    info.write_text(json.dumps(cfg, indent=2))
    manifest = []
    for c in args.categories:
        for s in args.seeds:
            for slot, path in enumerate(cfg["selection"][f"{c}_{s}"]):
                manifest.append(
                    [c, s, slot, path, json.dumps(angles(c, s, slot).tolist())]
                )
    save_csv(
        args.out / "supports.csv",
        pd.DataFrame(manifest, columns="category seed slot path angles".split()),
    )
    for c in args.categories:
        folder = args.cache / c
        b = Measures(args.data, c)
        if b.names != json.loads((folder / "queries.json").read_text()):
            raise ValueError(f"Cached test set differs for {c}")
        q = array(folder / "test.npy", len(b.names))
        gate = load_gate(folder, b.names)
        for s in args.seeds:
            run_one(args, c, s, cfg["selection"][f"{c}_{s}"], b, q, gate)
        del b, q, gate
        torch.cuda.empty_cache()
    summarize(args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    ap.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    ap.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    ap.add_argument("--shots", type=int, choices=SHOTS, nargs="+", default=SHOTS)
    ap.add_argument(
        "--mode", choices=["benchmark", "ablation", "full"], default="benchmark"
    )
    ap.add_argument(
        "--save-grids", action="store_true", help="Also write pre-gate patch grids."
    )
    args = ap.parse_args()
    for items in (args.categories, args.seeds, args.shots):
        if len(set(items)) != len(items):
            ap.error("Duplicate selections are not allowed")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(1):
        run(args)


if __name__ == "__main__":
    main()
