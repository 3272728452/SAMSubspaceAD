"""Build all features and masks from raw MVTec AD PNGs. No result tables are inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from segment_anything.utils.amg import (
    batched_mask_to_box,
    build_point_grid,
    calculate_stability_score,
)
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.ops import nms
from torchvision.transforms import functional as TF
from transformers import AutoImageProcessor, AutoModel

from .protocol import CATEGORIES, SEEDS, SHOTS, angles, save_npz, supports, tests
from .regions import hybrid, pixel, reduce_ids, reprompt


class Encoder(nn.Module):
    def __init__(self, folder):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(
            str(folder), local_files_only=True
        )
        self.model = (
            AutoModel.from_pretrained(str(folder), local_files_only=True).eval().cuda()
        )
        self.model.set_attn_implementation("eager")
        cfg = self.model.config
        if (
            cfg.model_type,
            cfg.patch_size,
            cfg.hidden_size,
            cfg.num_register_tokens,
        ) != ("dinov3_vit", 16, 768, 4):
            raise ValueError("Expected DINOv3 ViT-B/16 with four register tokens")

    @torch.no_grad()
    def forward(self, images, *, attentions=True):
        size = dict(height=512, width=512)
        inputs = self.processor(
            images=images,
            return_tensors="pt",
            do_resize=True,
            size=size,
            do_center_crop=False,
            crop_size=size,
        ).to("cuda")
        layers = self.model(
            **inputs, output_hidden_states=True, output_attentions=attentions
        ).hidden_states
        return (
            torch.stack([layers[i][:, 5:1029] for i in (-4, -5)]).mean(0).cpu().numpy()
        )


def similarity(x):
    f = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    u, v = np.indices((32, 32)).reshape(2, -1)
    per_corner = []
    for a in [u < 4, u >= 28]:
        for b in [v < 4, v >= 28]:
            per_corner.append(np.sort(f @ f[a & b].T, axis=1)[:, -3:].mean(1))
    scores = np.sort(per_corner, axis=0)[-2]
    center = float(np.median(scores[np.maximum(abs(u - 15.5), abs(v - 15.5)) < 4]))
    return center, cv2.resize(scores.reshape(32, 32), (512, 512))


def merge_background(rgb, lab, center, sim):
    bg = np.zeros_like(lab, bool)
    if center < 0.55:
        for i in np.unique(lab):
            if i > 0:
                inside = lab == i
                if np.median(sim[inside]) >= 0.60:
                    bg[inside] = True
        bg |= (lab == 0) & (sim >= 0.60)
    return hybrid(rgb, bg, center, sim, lab)


class SamRunner:
    """Same 32x32 grid and AMG thresholds as the pilot, one full crop.
    Avoid RLE round-trips. Filter predicted quality before expensive upsampling.
    """

    def __init__(self, checkpoint):
        self.model = (
            sam_model_registry["vit_b"](checkpoint=str(checkpoint)).eval().cuda()
        )
        self.predictor = SamPredictor(self.model)
        self.grid = torch.as_tensor(build_point_grid(32) * 1024, device="cuda")
        self.pe = self.model.prompt_encoder.get_dense_pe()

    @torch.no_grad()
    def run(self, rgb, second=True):
        pred = self.predictor
        pred.set_image(rgb)
        low = []
        quality = []
        for pts in self.grid.split(16):
            prompts = (
                pts[:, None, :],
                torch.ones((len(pts), 1), dtype=torch.int32, device="cuda"),
            )
            sparse, dense = self.model.prompt_encoder(
                points=prompts, boxes=None, masks=None
            )
            logits, scores = self.model.mask_decoder(
                image_embeddings=pred.features,
                image_pe=self.pe,
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
            )
            low.append(logits.flatten(0, 1))
            quality.append(scores.flatten())
        scores = torch.cat(quality)
        idx = torch.where(scores > 0.88)[0]
        keep_scores = scores[idx]
        del quality
        all_low = torch.cat(low)
        del low
        masks = []
        stable = []
        for sub in idx.split(48):
            if not len(sub):
                continue
            val = self.model.postprocess_masks(
                all_low[sub, None], pred.input_size, pred.original_size
            )[:, 0]
            stable.append(calculate_stability_score(val, 0.0, 1.0) >= 0.95)
            masks.append(val > 0)
        del all_low
        if masks:
            ok = torch.cat(stable)
            masks = torch.cat(masks)[ok]
            boxes = batched_mask_to_box(masks).float()
            keep = nms(boxes, keep_scores[ok], 0.7)
            base = masks[keep].cpu().numpy()
        else:
            base = np.zeros((0, 512, 512), bool)
        result = reprompt(pred, rgb, base) if second else base
        pred.reset_image()
        return result


def rgb(path):
    with Image.open(path) as f:
        return f.convert("RGB")


def extract_file(file, items, loader, net):
    if file.exists():
        assert np.load(file, mmap_mode="r").shape == (len(items), 1024, 768)
        return
    partial = file.with_suffix(".partial")
    data = np.lib.format.open_memmap(
        partial, mode="w+", dtype="float32", shape=(len(items), 1024, 768)
    )
    for i in range(0, len(items), 3):
        batch = [loader(x) for x in items[i : i + 3]]
        tokens = net(batch)
        data[i : i + len(batch)] = tokens.reshape(-1, 1024, 768)
    data.flush()
    del data
    partial.replace(file)


@torch.inference_mode()
def extra_support(file, im, row, native, net):
    """Match the historical multi-shot extraction schedule, including its batch shape."""
    if file.exists():
        assert np.load(file, mmap_mode="r").shape == (len(row), 1024, 768)
        return
    buf = np.empty((len(row), 1024, 768), dtype=np.float32)
    buf[0] = native
    for start in range(1, len(row), 6):
        batch = [TF.rotate(im, float(angle)) for angle in row[start : start + 6]]
        buf[start : start + len(batch)] = net(batch, attentions=False)
    if not np.isfinite(buf).all():
        raise FloatingPointError(f"Nonfinite support features for {file}")
    tmp = file.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.save(stream, buf)
    tmp.replace(file)


def segment(im, x, runner, support):
    center, sim = similarity(x)
    if not support and center >= 0.55:
        return np.zeros((512, 512), bool)
    image = np.asarray(im.resize((512, 512), Image.Resampling.BILINEAR))
    masks = runner.run(image)
    bg = merge_background(image, pixel(masks), center, sim)
    return reduce_ids(masks, bg).astype("int16") if support else bg


def digest(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing model file {path}. See README.md for the two checkpoints."
        )
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def build(args):
    root = args.data
    cache = args.cache
    refs = {s: supports(root, s, args.categories) for s in SEEDS}
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This implementation requires an NVIDIA GPU and CUDA-enabled PyTorch."
        )
    if not args.sam.is_file():
        raise FileNotFoundError(args.sam)
    weights = [
        args.dino / f
        for f in ["config.json", "preprocessor_config.json", "model.safetensors"]
    ] + [args.sam]
    signature = dict(schema=2, weights=[digest(f) for f in weights])
    cache.mkdir(parents=True, exist_ok=True)
    info = cache / "protocol.json"
    if info.exists() and json.loads(info.read_text()) != signature:
        raise ValueError(
            "Model files or cache format changed. Use a new --cache directory."
        )
    info.write_text(json.dumps(signature, indent=2))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    net = Encoder(args.dino)
    runner = SamRunner(args.sam)
    for c in args.categories:
        queries = tests(root, c)
        target = cache / c
        target.mkdir(exist_ok=True)
        plan = [p.relative_to(root).as_posix() for p in queries]
        manifest = target / "queries.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError(
                f"Test ordering changed in {c}. Use a new --cache directory."
            )
        manifest.write_text(json.dumps(plan))
        extract_file(target / "test.npy", queries, rgb, net)
        query = np.load(target / "test.npy", mmap_mode="r")
        print(f"{c}: {len(queries)} query features ready", flush=True)
        for s in args.seeds:
            for i, p in enumerate(refs[s][c][: max(args.shots)]):
                key = f"{s}_{i}"
                rel = p.relative_to(root).as_posix()
                dest = target / (key + ".npz")
                if dest.exists():
                    with np.load(dest) as z:
                        if str(z["path"]) != rel or not np.array_equal(
                            z["angles"], angles(c, s, i)
                        ):
                            raise ValueError(
                                f"Support selection changed for {c} {key}. Use a new cache."
                            )
                im = rgb(p)
                native = None
                if i and not dest.exists():
                    # Single-view transistor anchors use a batch of one in slot zero.
                    # Other native anchors originally ran in triples. Repeat the same
                    # input to reproduce that shape without loading unselected images.
                    is_first = any(refs[seed][c][0] == p for seed in SEEDS)
                    batch_size = 1 if c == "transistor" and is_first else 3
                    native = net([im] * batch_size)[0]
                for t, row in enumerate(angles(c, s, i)):
                    file = target / f"{key}_{t}.npy"
                    if i:
                        if native is None and not file.exists():
                            raise FileNotFoundError(
                                f"Incomplete cache at {file}. Use a new --cache directory."
                            )
                        extra_support(file, im, row, native, net)
                        continue
                    extract_file(
                        file,
                        row,
                        lambda a: TF.rotate(im, float(a)) if a else im,
                        net,
                    )
                if not dest.exists():
                    x = np.load(target / f"{key}_0.npy", mmap_mode="r")[0]
                    ids = segment(im, x, runner, True)
                    save_npz(dest, path=rel, angles=angles(c, s, i), ids=ids)
            print(f"{c}: seed {s} supports ready", flush=True)
        for i, p in enumerate(queries):
            dest = target / "background" / f"{i}.npz"
            if not dest.exists():
                bg = segment(rgb(p), query[i], runner, False)
                save_npz(dest, path=plan[i], bits=np.packbits(bg, axis=1))
            if (i + 1) % 25 == 0 or i + 1 == len(queries):
                print(f"{c}: test masks {i + 1}/{len(queries)}", flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument(
        "--dino",
        type=Path,
        required=True,
        help="Local Hugging Face DINOv3 ViT-B/16 folder",
    )
    ap.add_argument("--sam", type=Path, required=True, help="SAM ViT-B checkpoint")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    ap.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    ap.add_argument("--shots", type=int, choices=SHOTS, nargs="+", default=SHOTS)
    return ap


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with threadpool_limits(2), torch.no_grad():
        build(parser().parse_args())
