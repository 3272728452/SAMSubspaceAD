# PartSubAD
**Part-aware Soft Subspace Modeling for Few-Shot Anomaly Detection** · [中文复现说明](README.zh-CN.md)

PartSubAD fits a normal model from one, two or four defect-free images per category. It uses frozen DINOv3 features and SAM regions. There is no neural network training. This independent implementation includes the matched SubspaceAD baseline and the three-module ablation on MVTec AD.

[Setup](#setup) · [Quick check](#quick-check) · [Reproduce all experiments](#reproduce-all-experiments) · [Reference results](#reference-results) · [Ablations](#ablations) · [Output guide](#output-guide)

## Setup

Run the commands from the repository root. The reference environment used Python 3.10, Windows, PyTorch 2.7.1 with CUDA 12.8 and a 16 GB RTX 5080. An NVIDIA GPU with CUDA is required. The preparation and evaluation commands run sequentially. For the full experiment, allow about 56 GiB for FP32 feature arrays alone and at least 65 GiB of free space beyond the raw data and checkpoints. A single-category check takes much less space.

```bash
conda create -n partsubad python=3.10 -y
conda activate partsubad
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch, torchvision, segment_anything, transformers; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m unittest discover -s tests -v
```

The eight unit tests require no data, weights or GPU. See [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) for supported CUDA builds. The reference installation used Pillow 12.3.0 and safetensors 0.8.0. Changing libraries or hardware can affect interpolation, NMS, eigensolvers and ranking ties.

### Inputs

1. Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). Use the original 15-category dataset. For the quick check, only the complete `transistor` category is needed. Keep the original PNG names and splits. Point `--data` to the directory immediately above the category directories.
2. Obtain access to [DINOv3 ViT-B/16 pretrained on LVD-1689M](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) from Meta. Save the three files below together in a local Transformers model directory. The loader reads a directory and uses no Torch Hub repository. A single Meta-format .pth file is insufficient.
3. Obtain [SAM ViT-B](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) from the [original Segment Anything project](https://github.com/facebookresearch/segment-anything#model-checkpoints).

```text
data/mvtec/
  transistor/
    train/good/000.png
    test/good/000.png
    test/bent_lead/000.png
    ground_truth/bent_lead/000_mask.png
  bottle/ ...
weights/
  dinov3/
    config.json
    preprocessor_config.json
    model.safetensors
  sam_vit_b_01ec64.pth
```

Model file SHA-256 values for the reference run

| File | Digest |
| --- | --- |
| model.safetensors | `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b` |
| sam_vit_b_01ec64.pth | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |

All paths below can be replaced with absolute paths. Execution is offline after installation and input preparation. The repository contains no dataset files, generated masks, feature tensors, checkpoints or precomputed result files.

## Quick check

```bash
python -m partsubad.prepare --data data/mvtec --dino weights/dinov3 --sam weights/sam_vit_b_01ec64.pth --cache cache --categories transistor --seeds 42 --shots 1
python -m partsubad.evaluate --data data/mvtec --cache cache --categories transistor --seeds 42 --shots 1 --mode benchmark --out outputs/smoke
```

The quick check has **100 test images**, including normal and defective items. The selected support should be `transistor/train/good/204.png`. Inspect `outputs/smoke/summary.csv`. Reference image AUROC is 0.942917 for A and 0.984583 for PJB. PJB pixel AUROC is about 0.908386 and AU-PRO is about 0.725552. A single seed has no sample standard deviation, so its SD fields are empty. These values refer only to the transistor quick check.

## Reproduce all experiments

Prepare all 15 categories first. The default seed set is 42, 43, 44, 45, 46. The default shot set is 1, 2, 4. The same cache can be extended after a quick check.

```bash
python -m partsubad.prepare --data data/mvtec --dino weights/dinov3 --sam weights/sam_vit_b_01ec64.pth --cache cache
python -m partsubad.evaluate --data data/mvtec --cache cache --mode full --out outputs/full
```

**The full run includes the main comparison.** Its `all_metrics.csv` contains 3,525 rows, from 75 category–seed pairs with 11 one-shot conditions and 18 conditions at each larger shot count. The eight factorial cells, three reconstruction controls and seven multi-shot controls are detailed below.

For shorter runs, pick just one of these alternatives after preparation.

```bash
python -m partsubad.evaluate --data data/mvtec --cache cache --mode benchmark --out outputs/benchmark
python -m partsubad.evaluate --data data/mvtec --cache cache --mode ablation --out outputs/ablation
```

| Mode | Conditions | Full-dataset metric rows |
| --- | --- | ---: |
| benchmark | A, PJB | 450 |
| ablation | All eight module combinations plus HJB, SJB, MJB | 2,475 |
| full | Ablation plus IJB, C0JB–C2JB and L0JB–L2JB at 2 and 4 shots | 3,525 |

Both commands support subsets such as `--categories screw transistor --seeds 42 43 --shots 1 2 4`. Prepare at least the requested classes, seeds and maximum shot. Use a separate output directory for each configuration. Run only one writer per cache or output directory.

## Reference results

The following are five-seed macro averages from the fixed DINOv3-B/16, 512 × 512 experiment on 1,725 original MVTec AD test images. A is the SubspaceAD comparison under this backbone and sampling protocol. Published results using different encoders or resolutions are separate experiments.

| Shot | Arm | Image AUROC ± SD | Image AP | Pixel AUROC | AU-PRO |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | A | 0.960755 ± 0.008676 | 0.981558 | 0.970357 | 0.936222 |
| 1 | **PJB** | **0.974224 ± 0.006570** | 0.989727 | 0.975956 | 0.946549 |
| 2 | A | 0.964375 ± 0.006304 | 0.983498 | 0.972486 | 0.939994 |
| 2 | **PJB** | **0.977950 ± 0.004048** | 0.991402 | 0.978067 | 0.951522 |
| 4 | A | 0.967528 ± 0.008215 | 0.984755 | 0.973511 | 0.941983 |
| 4 | **PJB** | **0.980950 ± 0.004784** | 0.992087 | 0.979037 | 0.953863 |

### What stays fixed

- **Sampling.** Within each seed, shuffle sorted train/good PNGs in alphabetical category order with one Python RNG. Use nested prefixes of four normal images. Unrequested categories consume the same draws using standard split sizes. No support file list or previous experiment output is required.
- **Features.** Mean the DINOv3-B/16 hidden states at indices −4 and −5. Drop CLS and four register tokens. Retain 32 × 32 patches of dimension 768. Use two independent support passes, each with one native and 30 rotated views. Transistor uses only the native view. In [protocol.py](partsubad/protocol.py), the first support skips 768 CPU PyTorch draws to reproduce the original stream. Extra support angles use independent deterministic seeds. Test images are never augmented.
- **Baseline A.** Fit one global 99%-variance hard PCA per category, including rotation corners. Its covariance uses the first-pass mean.
- **P, part reconstruction.** SAM proposals and up to three rounds of new prompts yield support regions. Match positive region prototypes by mutual nearest neighbors with cosine similarity at least 0.80, a runner-up margin of 0.03 in both directions, one instance per source and pairwise agreement within a group. Pool all rows from matched regions before centering. This is the original proposal with full between-instance scatter (β = 1). Unmatched parts remain independent. Background and unassigned patches form their own groups. Exclude rotation corners.
- **Soft PCA.** Use first-pass group means for inference. In the second pass, center each group on its own second-pass mean. Normalize the sum of within-group scatter matrices W and each local scatter L to unit trace. Form C = (1 − α)W + αL with α = n/(n + 768) for n valid second-pass rows. Set t to the eigenvalue at 99% cumulative variance. A squared projection along eigenvalue λ contributes with weight [t/(λ+t)]². Use the minimum residual across candidate groups.
- **J, joint matching.** Concatenate the normalized patch and its normalized 3 × 3 neighborhood descriptor. Search within the first-pass supports with FP16 dot products, then measure the FP32 squared distance to that same anchor, divided by two. Fuse as √(residual × distance).
- **B, background suppression.** Use the image-specific SAM and DINO background rule. If support masks contain a separate background group, clear test pixels farther than 64 pixels from foreground after bilinear resizing and Gaussian smoothing. Disabling B leaves support-side background modeling intact.

### DINOv3 ViT-L/16 · Layers 16, 18 and 20

[Download DINOv3 ViT-L/16 from Meta](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/main) (`config.json`, `preprocessor_config.json` and `model.safetensors`).

This separate ViT-L experiment averaged layers 16, 18 and 20 for detection and layers 16 and 20 for background estimation. Results are macro averages over all 15 MVTec AD categories and five seeds (42–46).

| Shot | Arm | Image AUROC ± SD | Image AP | Pixel AUROC | AU-PRO |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1-shot | A | 0.969664 ± 0.008827 | 0.984043 | 0.974074 | 0.942629 |
| 1-shot | **PJB** | **0.981577 ± 0.007219** | 0.991836 | 0.978202 | 0.952923 |
| 2-shot | A | 0.972924 ± 0.005807 | 0.986268 | 0.975804 | 0.945917 |
| 2-shot | **PJB** | **0.984470 ± 0.003945** | 0.993276 | 0.979752 | 0.957405 |
| 4-shot | A | 0.975963 ± 0.006153 | 0.987313 | 0.976771 | 0.947759 |
| 4-shot | **PJB** | **0.987201 ± 0.004395** | 0.994393 | 0.980732 | 0.959903 |

## Ablations

Each entry is image AUROC. A and P are mutually exclusive reconstruction choices. Suffixes J and B turn on the other two modules.

| Arm | 1-shot | 2-shot | 4-shot |
| --- | ---: | ---: | ---: |
| A | 0.960755 | 0.964375 | 0.967528 |
| AB | 0.962876 | 0.966565 | 0.970449 |
| AJ | 0.968632 | 0.972585 | 0.975112 |
| AJB | 0.972096 | 0.975876 | 0.979094 |
| P | 0.964667 | 0.967555 | 0.969272 |
| PB | 0.969524 | 0.972950 | 0.976016 |
| PJ | 0.969774 | 0.972988 | 0.975411 |
| PJB | 0.974224 | 0.977950 | 0.980950 |

To isolate reconstruction, compare PJB with AJB. For matching compare PJB with PB, and for background compare PJB with PJ. These paired deletion effects can interact. The report also averages marginal gains across all six module orders and checks their sum against PJB − A.

| Additional arm | Controlled change |
| --- | --- |
| HJB | One valid-patch group with hard PCA. Relative to A, this also changes the covariance center. |
| SJB | Same valid rows as HJB, with soft reconstruction. |
| MJB | Collapse the positive foreground groups into one. Background and unassigned groups remain separate. |
| IJB | Separate foreground instances across supports, keeping pooled within-group statistics and pooled background and unassigned groups. |
| C0JB–C2JB | Cap every matched foreground group at its mean native patch count per instance. Preserve relative source counts and propagate deletions to both rotation passes. |
| L0JB–L2JB | Apply the same cap only to groups averaging at most 32 native patches per instance. |

C and L have three deterministic repeats. Their effects average the three metric differences within each seed. The retrieval bank and final background rule remain fixed.

## Output guide

- `run.json` records versions, model digests, GPU, options and support identities. `supports.csv` includes all support angles.
- `summary.csv` reports category macro averages per seed, then their mean and sample SD across seeds. `all_metrics.csv`, `by_seed.csv`, `by_class.csv` and `paired_pp.csv` support paired comparisons.
- `fits/<category>_<seed>/` contains image scores, evaluation rows, matches, group counts and patch budgets. Add `--save-grids` to retain pre-gate 32 × 32 score maps. Apply the same interpolation, blur and B rule for visualizations.
- `effects.csv`, `effects_per_seed.csv`, `effects_per_category.csv` and `interaction_vs_1shot.csv` report changes in **percentage points** for the ablation and full modes. The summary metrics use the 0–1 scale.

The image score averages the largest 2,621 pixels on the 512 × 512 map. Image AP uses scikit-learn average precision. Pixel AUROC pools all category pixels with tie handling. AU-PRO weights 8-connected regions equally and integrates over 300 negative-pixel quantiles up to FPR 0.30, normalized by 0.30. The last two metrics report maximum TPR at FPR ≤ 10% and minimum FPR at TPR ≥ 95%. Only the latter favors smaller values. Ground-truth labels are read by evaluation and never enter support fitting or retrieval.

### Resume and troubleshoot

Rerun the same commands to resume. The cache records model digests, test order and support paths. If images change in place, code changes, or a different software build is used, choose a fresh cache and output directory. Different checkpoints require a fresh cache. To regenerate summaries and audit image AUROC/AP from completed scores without inference, run

```bash
python -m partsubad.report --out outputs/full
```

If you run out of disk space, run the two stages one category at a time with a separate cache and output directory per category. For the five-seed headline numbers use all 15 categories with equal weights. If CUDA runs out of memory, close competing GPU jobs and run the steps sequentially. If scores differ, compare model digests, the support manifest, library versions and the single-category check first. Small floating point differences are expected across devices.

## Attribution

This project adapts [SubspaceAD](https://github.com/CLendering/SubspaceAD/tree/ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7) by Camile Lendering, Erkut Akdag and Egor Bondarev. Please cite the [SubspaceAD paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html), [DINOv3](https://github.com/facebookresearch/dinov3), [Segment Anything](https://github.com/facebookresearch/segment-anything) and [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) as appropriate. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code attribution. Download data and weights separately under the respective providers’ terms.
