# Reproduction report / 复现说明

[English](#english) | [中文](#中文)

## English

Run on 28–30 Dec 2026 with code at commit `2497cfc`: one formal run per model, followed by control experiments (section 5).

**Author's statement:** The author states that the results in the paper were correct at the time. The re-run used a different environment and gave different numbers. In the re-run, YOLOv8n-SPTS still improves on YOLOv8n, with mAP50 higher by 3.38 points on val and 2.43 points on test-dev, a smaller gain than in the paper. The original parameters are being requested from the original laboratory, and a comparison will be added once they are available.

Because the original experiment records and parameters are not currently at hand, the experiments were redone, and the results differ from the paper. The hardware and software are different, and the code may differ from what was used for the paper. Whether these differences caused the gap has not been tested.

With both models trained under the same settings, YOLOv8n-SPTS still improves on YOLOv8n: mAP50 is 3.38 points higher on val and 2.43 points higher on test-dev. This is much less than the 10.8 points in the paper.

**The paper's numbers were not reproduced.** YOLOv8n-SPTS beats the YOLOv8n baseline on all four metrics on both val and test, but both models are well below Table 1, and the gain is also much smaller than reported. The original training records are not currently available (see [Original records](#original-records)), so the paper's runs could not be compared directly.

### 1. Results

All values in %, differences in percentage points. `best.pt` is selected on val, so val numbers are slightly optimistic; test-dev was used only for the final evaluation.

**val (548 images)**

| Model | Source | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | Paper, Table 1 | 54.1 | 39.8 | 41.8 | 24.9 |
| YOLOv8n | This run | 45.98 | 34.90 | 35.17 | 20.58 |
| YOLOv8n | Difference | -8.12 | -4.90 | -6.63 | -4.32 |
| YOLOv8n-SPTS | Paper, Table 1 | 61.9 | 48.3 | 52.6 | 32.6 |
| YOLOv8n-SPTS | This run | 49.54 | 37.59 | 38.55 | 22.94 |
| YOLOv8n-SPTS | Difference | -12.36 | -10.71 | -14.05 | -9.66 |

**test-dev (1610 images)**

| Model | Source | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | Paper, Table 1 | 54.1 | 39.8 | 41.8 | 24.9 |
| YOLOv8n | This run | 39.27 | 31.64 | 28.60 | 16.12 |
| YOLOv8n | Difference | -14.83 | -8.16 | -13.20 | -8.78 |
| YOLOv8n-SPTS | Paper, Table 1 | 61.9 | 48.3 | 52.6 | 32.6 |
| YOLOv8n-SPTS | This run | 42.36 | 33.04 | 31.03 | 17.52 |
| YOLOv8n-SPTS | Difference | -19.54 | -15.26 | -21.57 | -15.08 |

**Gain of SPTS over the baseline**

| Source | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Paper, Table 1 | +7.8 | +8.5 | +10.8 | +7.7 |
| This run, val | +3.56 | +2.69 | +3.38 | +2.36 |
| This run, test-dev | +3.09 | +1.40 | +2.43 | +1.40 |

These are the main results, from one formal run per model with seed 0. Two more baseline seeds are reported in section 5. SPTS was run with one seed only, so its variation between seeds is unknown.

**Per-class mAP50, baseline → SPTS**

| Class | val | test-dev |
|---|---|---|
| pedestrian | 36.8 → 45.7 | 24.1 → 29.1 |
| people | 29.7 → 36.9 | 12.8 → 18.6 |
| bicycle | 9.2 → 11.5 | 6.5 → 8.3 |
| car | 76.8 → 81.6 | 67.9 → 71.5 |
| van | 41.2 → 42.6 | 32.2 → 34.2 |
| truck | 32.5 → 31.6 | 35.4 → 34.3 |
| tricycle | 24.5 → 24.0 | 15.8 → 14.0 |
| awning-tricycle | 12.8 → 14.7 | 15.8 → 18.7 |
| bus | 49.6 → 52.7 | 52.2 → 53.8 |
| motor | 38.6 → 44.2 | 23.4 → 27.8 |

### 2. Settings

| Item | Paper | This run |
|---|---|---|
| Dataset | VisDrone2019-DET, 6471 / 548 / 1610 | Same |
| Input size | 640×640 | Same |
| Epochs / early stopping | 300 / 50 | Same |
| Optimizer | SGD | Same |
| Other parameters | "Default" | Ultralytics 8.0.227 defaults (lr0 0.01, linear decay) |
| Ultralytics version | Not stated | 8.0.227 (this repository) |
| Batch size | Not stated | 8 for both models (16 did not fit in 8 GB for SPTS) |
| Pretrained weights | Not stated | COCO `yolov8n.pt` for both models |
| Random seed | Not stated | 0, deterministic mode |
| Split used for Table 1 | Not stated explicitly; test-dev is described as being for final testing and algorithm comparison | val and test-dev both reported |
| GPU | RTX 3090 24 GB | RTX 4070 Laptop 8 GB |
| Python / PyTorch / CUDA | 3.8 / 1.11.0 / 12.1 | 3.11 / 2.5.1 / 12.1 |
| OS | Windows 10 | Windows 11 |

How the two runs differed from each other:

- **SPTS** ran all 300 epochs (best: 282). It was stopped during epoch 10 because of GPU memory overflow and resumed from the epoch 9 checkpoint, so its data order differs from an uninterrupted run.
- **Baseline** stopped early at epoch 273 (best: 223), with no interruption.
- After the resume, and for the whole baseline run, training was started through a small wrapper that clears PyTorch's idle memory cache and logs memory use. It does not change the model, data, hyperparameters or evaluation.

### 3. Implementation choices

- **Stride of the Conv before each SPD-Conv.** The paper does not give it. The last three are set to 1, which is what the stated 160/80/40 head sizes require.
- **Number of heads.** Fig. 4 draws four heads (160/80/40/20). Fig. 1 and the text describe three, with 20×20 removed. This code follows Fig. 1.
- **Corrections.** `SPDConv`, `SPPFCSPC` and the weight files in early versions of this repository were wrong and have been corrected or removed.

### 4. Why the results differ

#### Confirmed

- **The gap is not specific to SPTS.** The unmodified YOLOv8n baseline is also 6.63 points below the paper in val mAP50.
- **The choice of split does not explain it.** Neither val nor test-dev matches Table 1 for either model.
- **These runs were not cut short.** After epoch 200, val mAP50 rose by at most 0.3 points in every run, including the control runs. This holds for the settings used here only.
- **The label conversion did not lose boxes.** The number of labels matches the valid annotations in every image of all three splits.
- **The 300-detections-per-image limit is not a major factor.** Only 3 of 548 val images and 7 of 1610 test-dev images contain more than 300 objects.
- **Pretrained weights did not help both models equally.** 319 of 355 items were loaded for the baseline but only 49 of 427 for SPTS. The effect on accuracy has not been measured.
- **The seeds and batch sizes tried do not explain the baseline gap.** Four baseline runs (seeds 0, 1, 2 at batch 8; seed 0 at batch 16) gave val mAP50 between 34.94 and 35.94. The highest is still 5.86 points below the paper (A2, A3).
- **Evaluation input size does not explain the SPTS numbers.** At 640, 800, 960 and 1280, val mAP50 for SPTS was at most 42.99, against 52.6 in the paper. Even on its own training images at 640 it reached only 48.23 (A1).

#### Possible (not verified)

| Hypothesis | Why it is plausible | How to test |
|---|---|---|
| The paper used a different Ultralytics version or codebase | The paper compares against YOLOv10n, which is not in this repository's 8.0.227 code, so at least that model was run with other code | Find the original code, or repeat the baseline with another version |
| Little pretraining held back the SPTS gain | 49/427 vs 319/355 items loaded | Train both from scratch (B1, B2) |
| The paper's baseline was evaluated at a larger input size | At 960, the baseline here gives mAP50 42.08 and mAP50-95 25.41, close to Table 1. Against it: the paper states 640, P is still 4.95 points lower, and SPTS does not match at any size, so this may be coincidence | Original evaluation command or logs |
| Random variation or batch size affects SPTS more than the baseline | SPTS was run with one seed and one batch size only | More SPTS seeds (C1); SPTS at batch 16 on a larger GPU |
| The original SPTS network differs from this one | Strides and some other details are not given in the paper | Original config, or module ablation (C2) |

Fig. 6 gives one more clue: by eye, its curves end close to the Table 1 values. Table 1 may therefore come from val, since training curves are normally computed on val. Those curves are also still rising at epoch 300, while the runs here flatten after about epoch 200. This is a reading of a small figure, not a measurement.

#### Unknown

- Why the baseline is 6.63 points lower in val mAP50 (5.86 to 6.86 across the four baseline runs): **cause not determined.**
- Why the SPTS gain is +3.38 rather than +10.8 points: **cause not determined.**

### 5. Control experiments

These supplement the results in section 1 and do not replace them. The settings were fixed before the runs started, and everything was evaluated on val only (plus the training split in A1). All runs finished normally and all are listed, except a one-epoch trial that checked whether batch 16 fits in memory. Values in %.

**A1. Existing `best.pt` files at other input sizes (evaluation only)**

| Model | Split, input size | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | val, 640 | 45.95 | 34.89 | 35.17 | 20.58 |
| YOLOv8n | val, 800 | 50.12 | 38.32 | 39.82 | 23.81 |
| YOLOv8n | val, 960 | 49.15 | 41.77 | 42.08 | 25.41 |
| YOLOv8n | val, 1280 | 51.17 | 43.37 | 43.93 | 26.38 |
| YOLOv8n | train, 640 | 57.03 | 41.18 | 44.23 | 26.68 |
| YOLOv8n-SPTS | val, 640 | 49.54 | 37.59 | 38.56 | 22.95 |
| YOLOv8n-SPTS | val, 800 | 50.66 | 41.57 | 42.18 | 25.41 |
| YOLOv8n-SPTS | val, 960 | 49.75 | 42.90 | 42.99 | 25.84 |
| YOLOv8n-SPTS | val, 1280 | 50.48 | 42.76 | 42.03 | 24.68 |
| YOLOv8n-SPTS | train, 640 | 58.07 | 45.03 | 48.23 | 29.41 |

These used evaluation batch 4, so val at 640 differs from section 1 by up to 0.03 points.

**A2 and A3. Baseline with other seeds and batch 16 (val, 640)**

| Run | Seed | Batch | Epochs (best) | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| Formal baseline | 0 | 8 | 273 (223) | 45.98 | 34.90 | 35.17 | 20.58 |
| A2 | 1 | 8 | 300 (264) | 46.59 | 35.36 | 35.94 | 21.03 |
| A2 | 2 | 8 | 236 (186) | 46.59 | 34.36 | 35.28 | 20.66 |
| A3 | 0 | 16 | 227 (177) | 44.08 | 35.31 | 34.94 | 20.38 |
| Paper, Table 1 | – | – | – | 54.1 | 39.8 | 41.8 | 24.9 |

- **Seeds.** Over the three seeds at batch 8, mAP50 averages 35.46 and spans 0.77 points. Three runs give only a rough idea of the spread.
- **Batch.** Batch 16 changed mAP50 by -0.23 points against the formal baseline, less than the spread between seeds. P fell by 1.90 points, more than the 0.61-point spread between seeds, but with a single batch 16 run this cannot be attributed to batch size.
- **SPTS against all baseline runs.** The one SPTS run (mAP50 38.55) is above all four baseline runs on all four metrics, by 2.61 to 3.61 points in mAP50. The paper reports +10.8.

**Not run**

No further training is planned. Times are estimates for the same laptop, assuming all 300 epochs.

| ID | Experiment | Question | Time |
|---|---|---|---|
| B1 | Baseline from scratch | Effect of pretraining on the baseline | 6 h |
| B2 | SPTS from scratch | Gain when neither model is pretrained | 14 h |
| C1 | SPTS, seeds 1 and 2 | Is the SPTS gain stable? | 29 h |
| C2 | Baseline plus one module at a time: SPD-Conv, SPPFCSPC, TSFP | Which module contributes what? | 18–43 h |

Training parameters and per-epoch metrics for all five full training runs, the weights of the two formal runs, and the scripts are in [`reproduction/`](reproduction/README.md). The full console logs are kept locally.

### Original records

A read-only search of the author's user folder on the current computer found no original weights, `results.csv`, `args.yaml` or VisDrone training logs. The older SPTS logs in `runs/detect/train4` and `train8` used a different dataset (`PoseData`) and contain no results. The author has no copy of the original records, including on an older computer, and is requesting the original parameters from the original laboratory. Until they are available, the numbers in Table 1 cannot be checked against the original runs.

---

## 中文

运行时间为 2026 年 12 月 28 至 30 日，代码为 commit `2497cfc`。每个模型正式跑一次，之后做了对照实验（第 5 节）。

**作者声明：** 作者表示，论文结果在当时是正确的。这次重做的环境与当时不同，得到的数字也不同。重做实验中，YOLOv8n-SPTS 相对 YOLOv8n 仍有提升，mAP50 在 val 上高 3.38 个百分点，在 test-dev 上高 2.43 个百分点，提升幅度小于论文。目前正在向原实验室索要当时的参数，拿到后会补充对比结果。

由于目前手头没有原始实验记录和参数，我们重做了实验，结果与论文不同。这次的设备和软件环境与当时不同，代码也可能与当时不同。这些不同是否造成了差距，没有验证过。

在相同的训练设置下，YOLOv8n-SPTS 相对 YOLOv8n 仍有提升：mAP50 在 val 上高 3.38 个百分点，在 test-dev 上高 2.43 个百分点，明显小于论文中的 10.8 个百分点。

**本次没有复现出论文的数字。** YOLOv8n-SPTS 在 val 和 test 上的四项指标都高于 YOLOv8n 基线，但两个模型都明显低于论文表 1，提升幅度也比论文小得多。目前没有原始训练记录（见[原始记录](#原始记录)），所以无法与论文当时的运行直接比对。

### 1. 结果对比

数值单位为 %，差值为百分点。`best.pt` 按 val 指标选出，所以 val 数字略偏乐观；test-dev 只用于最终评估。

**val（548 张）**

| 模型 | 来源 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | 论文表 1 | 54.1 | 39.8 | 41.8 | 24.9 |
| YOLOv8n | 本次 | 45.98 | 34.90 | 35.17 | 20.58 |
| YOLOv8n | 差值 | -8.12 | -4.90 | -6.63 | -4.32 |
| YOLOv8n-SPTS | 论文表 1 | 61.9 | 48.3 | 52.6 | 32.6 |
| YOLOv8n-SPTS | 本次 | 49.54 | 37.59 | 38.55 | 22.94 |
| YOLOv8n-SPTS | 差值 | -12.36 | -10.71 | -14.05 | -9.66 |

**test-dev（1610 张）**

| 模型 | 来源 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | 论文表 1 | 54.1 | 39.8 | 41.8 | 24.9 |
| YOLOv8n | 本次 | 39.27 | 31.64 | 28.60 | 16.12 |
| YOLOv8n | 差值 | -14.83 | -8.16 | -13.20 | -8.78 |
| YOLOv8n-SPTS | 论文表 1 | 61.9 | 48.3 | 52.6 | 32.6 |
| YOLOv8n-SPTS | 本次 | 42.36 | 33.04 | 31.03 | 17.52 |
| YOLOv8n-SPTS | 差值 | -19.54 | -15.26 | -21.57 | -15.08 |

**SPTS 相对基线的提升**

| 来源 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 论文表 1 | +7.8 | +8.5 | +10.8 | +7.7 |
| 本次 val | +3.56 | +2.69 | +3.38 | +2.36 |
| 本次 test-dev | +3.09 | +1.40 | +2.43 | +1.40 |

以上是主要结果，每个模型用种子 0 正式跑一次。基线另外两个种子的结果见第 5 节。SPTS 只跑了一个种子，它在不同种子之间的波动未知。

**各类别 mAP50，基线 → SPTS**

| 类别 | val | test-dev |
|---|---|---|
| pedestrian | 36.8 → 45.7 | 24.1 → 29.1 |
| people | 29.7 → 36.9 | 12.8 → 18.6 |
| bicycle | 9.2 → 11.5 | 6.5 → 8.3 |
| car | 76.8 → 81.6 | 67.9 → 71.5 |
| van | 41.2 → 42.6 | 32.2 → 34.2 |
| truck | 32.5 → 31.6 | 35.4 → 34.3 |
| tricycle | 24.5 → 24.0 | 15.8 → 14.0 |
| awning-tricycle | 12.8 → 14.7 | 15.8 → 18.7 |
| bus | 49.6 → 52.7 | 52.2 → 53.8 |
| motor | 38.6 → 44.2 | 23.4 → 27.8 |

### 2. 设置对比

| 项目 | 论文 | 本次 |
|---|---|---|
| 数据集 | VisDrone2019-DET，6471 / 548 / 1610 | 同 |
| 输入尺寸 | 640×640 | 同 |
| 轮数 / 早停 | 300 / 50 | 同 |
| 优化器 | SGD | 同 |
| 其他参数 | “默认” | Ultralytics 8.0.227 默认值（lr0 0.01，线性衰减） |
| Ultralytics 版本 | 论文未说明 | 8.0.227（本仓库） |
| batch | 论文未说明 | 两个模型都是 8（SPTS 用 16 时 8 GB 显存不够） |
| 预训练权重 | 论文未说明 | 两个模型都用 COCO 的 `yolov8n.pt` |
| 随机种子 | 论文未说明 | 0，确定性模式 |
| 表 1 的评估划分 | 论文未明确说明；正文称 test-dev 用于最终测试和算法比较 | val 和 test-dev 都报告 |
| GPU | RTX 3090 24 GB | RTX 4070 Laptop 8 GB |
| Python / PyTorch / CUDA | 3.8 / 1.11.0 / 12.1 | 3.11 / 2.5.1 / 12.1 |
| 操作系统 | Windows 10 | Windows 11 |

两次运行之间的差别：

- **SPTS** 跑满 300 轮，最佳为第 282 轮。第 10 轮因显存溢出停止，从第 9 轮的检查点续训，所以数据顺序与不中断时不同。
- **基线** 在第 273 轮早停，最佳为第 223 轮，没有中断。
- SPTS 续训之后以及整个基线训练，都通过一个小脚本启动。它只清理 PyTorch 的闲置显存缓存并记录显存，不改变网络、数据、超参数或评估。

### 3. 实现上的选择

- **SPD-Conv 前面 Conv 的 stride：** 论文没有写。按论文给出的 160/80/40 检测头尺寸推算，后三个设为 1。
- **检测头数量：** 论文图 4 画了四个（160/80/40/20），图 1 和正文是去掉 20×20 后的三个。本代码按图 1 实现。
- **更正：** 仓库早期版本的 `SPDConv`、`SPPFCSPC` 和权重文件有误，已更正或移除。

### 4. 差异原因

#### 已证实

- **差距不只出现在 SPTS 上。** 未修改的 YOLOv8n 基线，val mAP50 也比论文低 6.63 个点。
- **评估划分解释不了差距。** 两个模型在 val 和 test-dev 上都与表 1 对不上。
- **不是训练提前结束造成的。** 第 200 轮以后，每次运行（包括对照实验）的 val mAP50 最多只再升 0.3 个点。这只对本次设置成立。
- **标签转换没有漏框。** 三个划分里，每张图的标签数都与有效标注数一致。
- **每图最多 300 个检测框的限制不是主要因素。** 目标超过 300 个的图，val 548 张里只有 3 张，test-dev 1610 张里只有 7 张。
- **两个模型得到的预训练权重不对等。** 基线载入 319/355 项，SPTS 只有 49/427 项。这对精度的影响还没有测过。
- **试过的种子和 batch 解释不了基线的差距。** 四次基线运行（batch 8 的种子 0、1、2，以及 batch 16 的种子 0）的 val mAP50 在 34.94 到 35.94 之间，最高的一次仍比论文低 5.86 个点（A2、A3）。
- **评估输入尺寸解释不了 SPTS 的数字。** 在 640、800、960、1280 下，SPTS 的 val mAP50 最高为 42.99，论文为 52.6。即使在它自己的训练图片上（640），也只有 48.23（A1）。

#### 可能原因（推测，未验证）

| 推测 | 依据 | 怎么验证 |
|---|---|---|
| 论文用了别的 Ultralytics 版本或代码 | 论文对比了 YOLOv10n，而本仓库的 8.0.227 代码里没有它，说明至少这个模型用的是别的代码 | 找到原始代码，或换版本重跑基线 |
| SPTS 载入的预训练权重少，压低了提升 | 载入 49/427 项，基线为 319/355 项 | 两个模型都从头训练（B1、B2） |
| 论文的基线是用更大的输入尺寸评估的 | 本次基线在 960 下 mAP50 为 42.08、mAP50-95 为 25.41，接近表 1。不支持的证据：论文写的是 640，P 仍低 4.95 个点，而且 SPTS 在任何尺寸下都对不上，所以可能只是巧合 | 找到原始评估命令或日志 |
| 随机波动或 batch 对 SPTS 的影响比对基线大 | SPTS 只跑了一个种子和一种 batch | 增加 SPTS 的种子（C1）；用显存更大的 GPU 跑 SPTS batch 16 |
| 原始 SPTS 网络与现在的不同 | 论文没写 stride 等细节 | 找到原始配置，或做模块消融（C2） |

论文图 6 还有一条线索：目测曲线终点与表 1 的数值接近。训练曲线通常在 val 上计算，所以表 1 可能来自 val。另外，图中曲线到第 300 轮仍在上升，而本次约第 200 轮后就基本持平。这是对一张小图的目测，不是测量结果。

#### 未知

- 基线的 val mAP50 为什么低 6.63 个点（四次基线运行为 5.86 到 6.86）：**原因未确定。**
- SPTS 的提升为什么是 +3.38 而不是 +10.8 个点：**原因未确定。**

### 5. 对照实验

这些结果是对第 1 节的补充，不替换正式结果。设置在开跑前已定好，只在 val 上评估（A1 另加训练集）。所有运行都正常结束，并全部列出；只有一次确认 batch 16 显存够用的 1 轮试跑没有列入。数值单位为 %。

**A1. 现有 `best.pt` 换输入尺寸评估（不训练）**

| 模型 | 划分，输入尺寸 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | val，640 | 45.95 | 34.89 | 35.17 | 20.58 |
| YOLOv8n | val，800 | 50.12 | 38.32 | 39.82 | 23.81 |
| YOLOv8n | val，960 | 49.15 | 41.77 | 42.08 | 25.41 |
| YOLOv8n | val，1280 | 51.17 | 43.37 | 43.93 | 26.38 |
| YOLOv8n | 训练集，640 | 57.03 | 41.18 | 44.23 | 26.68 |
| YOLOv8n-SPTS | val，640 | 49.54 | 37.59 | 38.56 | 22.95 |
| YOLOv8n-SPTS | val，800 | 50.66 | 41.57 | 42.18 | 25.41 |
| YOLOv8n-SPTS | val，960 | 49.75 | 42.90 | 42.99 | 25.84 |
| YOLOv8n-SPTS | val，1280 | 50.48 | 42.76 | 42.03 | 24.68 |
| YOLOv8n-SPTS | 训练集，640 | 58.07 | 45.03 | 48.23 | 29.41 |

评估 batch 为 4，所以 val 640 的数字与第 1 节最多相差 0.03 个点。

**A2 和 A3. 基线换种子、换 batch 16（val，640）**

| 运行 | 种子 | batch | 轮数（最佳） | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| 正式基线 | 0 | 8 | 273（223） | 45.98 | 34.90 | 35.17 | 20.58 |
| A2 | 1 | 8 | 300（264） | 46.59 | 35.36 | 35.94 | 21.03 |
| A2 | 2 | 8 | 236（186） | 46.59 | 34.36 | 35.28 | 20.66 |
| A3 | 0 | 16 | 227（177） | 44.08 | 35.31 | 34.94 | 20.38 |
| 论文表 1 | – | – | – | 54.1 | 39.8 | 41.8 | 24.9 |

- **种子：** batch 8 的三个种子，mAP50 平均 35.46，最高与最低相差 0.77 个点。只有三次运行，只能粗略反映波动。
- **batch：** batch 16 的 mAP50 比正式基线低 0.23 个点，小于种子之间的差别。P 低了 1.90 个点，大于种子之间的 0.61 个点，但 batch 16 只跑了一次，不能断定是 batch 造成的。
- **SPTS 与所有基线运行比较：** 唯一一次 SPTS 运行（mAP50 38.55）的四项指标都高于全部四次基线运行，mAP50 高 2.61 到 3.61 个点。论文为 +10.8。

**没有运行的实验**

目前不打算继续训练。用时按同一台笔记本、跑满 300 轮估算。

| 编号 | 实验 | 要回答的问题 | 用时 |
|---|---|---|---|
| B1 | 基线从头训练 | 预训练对基线的影响 | 6 小时 |
| B2 | SPTS 从头训练 | 两者都不用预训练时的提升 | 14 小时 |
| C1 | SPTS，随机种子 1 和 2 | SPTS 的提升是否稳定 | 29 小时 |
| C2 | 基线每次只加一个模块：SPD-Conv、SPPFCSPC、TSFP | 各模块分别贡献多少 | 18–43 小时 |

五次完整训练的参数和每轮指标、两次正式训练的权重以及脚本都在 [`reproduction/`](reproduction/README.md)。完整的控制台日志保存在本地。

### 原始记录

在作者当前电脑的用户文件夹里做了只读搜索，没有找到原始权重、`results.csv`、`args.yaml` 或 VisDrone 训练日志。`runs/detect/train4` 和 `train8` 里的旧 SPTS 日志用的是另一个数据集（`PoseData`），也没有结果。作者手头（包括旧电脑上）没有原始记录，正在向原实验室索要当时的参数。拿到之前，表 1 的数字无法与当时的运行核对。
