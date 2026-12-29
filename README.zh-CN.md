# PartSubAD 复现指南

[English README](README.md) · [预处理](partsubad/prepare.py) · [模型](partsubad/model.py) · [评测](partsubad/evaluate.py) · [汇总](partsubad/report.py)

本仓库复现 MVTec AD 上的 1、2、4-shot 主实验、三模块消融和多样本部件数量对照。使用冻结的 DINOv3 ViT-B/16 和 SAM ViT-B。每类只需要 1、2 或 4 张正常支持图拟合模型，无需训练神经网络。

## 1. 安装环境

在仓库根目录执行以下命令。参考环境为 Windows、Python 3.10、RTX 5080 16 GB。运行预处理和评测需要 NVIDIA GPU 以及支持 CUDA 的 PyTorch。两步依次运行。完整实验仅 FP32 特征就约占 56 GiB，建议在数据集和权重之外预留至少 65 GiB。

```bash
conda create -n partsubad python=3.10 -y
conda activate partsubad
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch, torchvision, segment_anything, transformers; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m unittest discover -s tests -v
```

单元测试可以在没有数据集、模型权重和 GPU 的环境中执行。其他 CUDA 版本请参考 [PyTorch 对应版本安装命令](https://pytorch.org/get-started/previous-versions/)。

## 2. 准备原始文件

- 从 [MVTec AD 官网](https://www.mvtec.com/company/research/datasets/mvtec-ad) 获取原始 15 类数据。保留原始文件名、训练集、测试集和标注目录。快速验证只需要完整的 transistor 类。
- 从 [Meta 的 DINOv3 ViT-B/16 模型页](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) 申请访问并下载下列三个文件。`--dino` 指向包含配置和权重的 Transformers 文件夹。单个 Meta 格式的 .pth 文件无法直接使用。
- 下载 [SAM ViT-B 权重](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)。两个模型的 SHA-256 校验值见[英文说明](README.md#inputs)。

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

下面所有路径均可替换为其他目录或绝对路径。`--data` 指向各类别的上一级目录。无需下载历史缓存、外部预处理清单或结果表。

## 3. 快速检查

```bash
python -m partsubad.prepare --data data/mvtec --dino weights/dinov3 --sam weights/sam_vit_b_01ec64.pth --cache cache --categories transistor --seeds 42 --shots 1
python -m partsubad.evaluate --data data/mvtec --cache cache --categories transistor --seeds 42 --shots 1 --mode benchmark --out outputs/smoke
```

检查 `outputs/smoke/supports.csv`，所选晶体管应为 `transistor/train/good/204.png`。再打开 `outputs/smoke/summary.csv`。本次只有一个种子，标准差栏为空。

| 模型 | 测试图数量 | 整图 AUROC | 整图 AP | 像素 AUROC | AU-PRO |
|---|---:|---:|---:|---:|---:|
| A | 100 | 0.942917 | 0.921582 | 0.863406 | 0.649496 |
| PJB | 100 | 0.984583 | 0.975196 | 0.908386 | 0.725552 |

## 4. 完整复现

准备好全部 15 类后，执行以下两行即可复现主表和所有消融。预处理会复用快检已经生成的文件。

```bash
python -m partsubad.prepare --data data/mvtec --dino weights/dinov3 --sam weights/sam_vit_b_01ec64.pth --cache cache
python -m partsubad.evaluate --data data/mvtec --cache cache --mode full --out outputs/full
```

默认种子 42 至 46，默认 shot 为 1、2、4。若只需要主表或常规消融，预处理完毕后可以单独运行相应命令。

```bash
python -m partsubad.evaluate --data data/mvtec --cache cache --mode benchmark --out outputs/benchmark
python -m partsubad.evaluate --data data/mvtec --cache cache --mode ablation --out outputs/ablation
```

| 模式 | 实验范围 | 15 类五种子指标行数 |
|---|---|---:|
| benchmark | A 和 PJB 主实验 | 450 |
| ablation | 8 个三模块组合及 HJB、SJB、MJB | 2,475 |
| full | 以上全部及 2、4-shot 的 7 个附加对照 | 3,525 |

两个命令都可以追加 `--categories screw transistor --seeds 42 43 --shots 1 2 4`。评测的范围不能超出已生成的缓存。不同配置使用不同的 `--out`。中断后重复原命令即可继续。不要同时向同一个缓存或结果目录写入。

### DINOv3 ViT-L/16 第 16、18、20 层实验结果

[下载 Meta 官方 DINOv3 ViT-L/16 权重及配置](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/main)（`config.json`、`preprocessor_config.json`、`model.safetensors`）。

本组 ViT-L 实验对第 16、18、20 层特征取平均用于检测，对第 16、20 层特征取平均用于背景估计。实测结果先对 MVTec AD 全部 15 类等权平均，再对 5 个种子（42–46）汇总。

| 设置 | 方法 | 整图 AUROC ± 标准差 | 整图 AP | 像素 AUROC | AU-PRO |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1-shot | A | 0.969664 ± 0.008827 | 0.984043 | 0.974074 | 0.942629 |
| 1-shot | **PJB** | **0.981577 ± 0.007219** | 0.991836 | 0.978202 | 0.952923 |
| 2-shot | A | 0.972924 ± 0.005807 | 0.986268 | 0.975804 | 0.945917 |
| 2-shot | **PJB** | **0.984470 ± 0.003945** | 0.993276 | 0.979752 | 0.957405 |
| 4-shot | A | 0.975963 ± 0.006153 | 0.987313 | 0.976771 | 0.947759 |
| 4-shot | **PJB** | **0.987201 ± 0.004395** | 0.994393 | 0.980732 | 0.959903 |

## 5. 如何核对三模块

**完整方法为 PJB**。A 与 P 代表两种重建分支，J 为单块和邻域同位置联合匹配，B 为背景处理。表中是原始测试图上各组的整图 AUROC。

| 组别 | 重建 | 联合匹配 | 背景处理 | 1-shot | 2-shot | 4-shot |
|---|---|---|---|---:|---:|---:|
| A | 全局硬 PCA | 关 | 关 | 0.960755 | 0.964375 | 0.967528 |
| AB | 全局硬 PCA | 关 | 开 | 0.962876 | 0.966565 | 0.970449 |
| AJ | 全局硬 PCA | 开 | 关 | 0.968632 | 0.972585 | 0.975112 |
| AJB | 全局硬 PCA | 开 | 开 | 0.972096 | 0.975876 | 0.979094 |
| P | 部件软 PCA | 关 | 关 | 0.964667 | 0.967555 | 0.969272 |
| PB | 部件软 PCA | 关 | 开 | 0.969524 | 0.972950 | 0.976016 |
| PJ | 部件软 PCA | 开 | 关 | 0.969774 | 0.972988 | 0.975411 |
| PJB | 部件软 PCA | 开 | 开 | **0.974224** | **0.977950** | **0.980950** |

- PJB 减 AJB 衡量替换重建模块的增益。PJB 减 PB 衡量联合匹配。PJB 减 PJ 衡量背景处理。三个增益存在交互，不能直接相加。
- HJB 在有效特征上做全局硬 PCA，同时更改了第二轮中心化。SJB 改为软重建。MJB 将正编号前景合成一组，保留背景与未分配组。MJB 到 PJB 衡量前景细分的增益。
- 多样本 IJB 将前景按实例分开，仍共享组内统计。C0JB 至 C2JB 限制所有成功匹配的部件的原生块数。L0JB 至 L2JB 只限制平均每个实例不超过 32 个原生块的小部件。限量方案各做三次重复，检索库和背景处理保持不变。

## 6. 复现口径

1. 每个种子按固定类别顺序打乱正常图，取前 1、2、4 张作为嵌套支持集。第一张图的角度复用原随机流的偏移，额外图片使用独立固定随机种子。[抽样代码](partsubad/protocol.py) 同时保证只跑单类时支持图不变。
2. 所有方法使用 512 × 512 输入，对 DINOv3 倒数第 4、5 层特征取平均。每张图产生 32 × 32 个 768 维特征。支持图使用两轮独立旋转，每轮为原图加 30 个旋转视图，晶体管不旋转。测试图不增强。
3. A 使用包括旋转补角在内的整图特征，保留 99% 方差并硬截断。P 使用 SAM 二次提示划分部件，正编号区域按双向最近邻匹配，余弦相似度至少 0.80、双向领先次优至少 0.03。每组同图至多一个部件，所有实例两两匹配。直接合并同组样本后中心化，即原提案 β = 1。未匹配前景保持各自独立，背景和未分配区域各成一组，旋转补角排除。
4. 第一轮估计重建中心。第二轮按组重新中心化，局部散布和共享组内散布分别按迹归一化。局部权重为 n/(n+768)，n 是第二轮有效特征行数。以混合矩阵累计方差达到 99% 的特征值 t 为过渡尺度，每个方向的平方残差权重为 [t/(λ+t)]²。对所有候选模型取最小残差。
5. J 将单块与其 3 × 3 邻域描述拼接，检索同一位置，距离与重建分数取几何平均。B 仅在支持图有独立背景时启用。对热力图插值和平滑后，保留测试图前景以及外扩 64 像素的区域，清除其他区域的分数。关闭 B 时，支持侧仍保留背景 PCA。
6. 整图分数取最高的 2,621 个像素的平均值。像素 AUROC 在同类所有测试像素上统一计算。AU-PRO 按 8 连通真值缺陷区域等权，在误报率 0 至 0.30 上积分并归一化。每个种子先做 15 类等权平均，再对五个种子求均值和样本标准差。原论文不同主干下的数值不适合作为此配置的验收标准。

## 7. 输出与排查

- `summary.csv` 显示各 shot、各组的六个指标及标准差。[完整主表](README.md#reference-results) 同时列出了整图 AP、像素 AUROC 和 AU-PRO。
- `all_metrics.csv`、`by_seed.csv`、`by_class.csv` 分别保存逐实验、逐种子和逐类结果。指标为 0 到 1 的小数，`paired_pp.csv` 与 `effects.csv` 的变化量为百分点。
- `fits/<类别>_<种子>/` 下有逐图分数、匹配分组、有效特征数和预算记录。评测时增加 `--save-grids` 可保存背景清零之前的 32 × 32 网格。
- 只重新核对排名及汇总时，执行 `python -m partsubad.report --out outputs/full`。所有消融都用同一类别、种子和 shot 配对。
- 如更换了原始文件、模型、代码或环境，请指定新的缓存和输出目录。出现差异时先比对模型校验值、支持图、旋转角和快检结果。硬件、库版本以及极小的数值差异均可能影响掩码、并列排名和定位指标。

代码来源与署名见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。数据和模型权重由各自的提供方单独分发。
