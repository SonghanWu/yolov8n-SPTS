# Reproduction report / 复现说明

[English](#english) | [中文](#中文)

## English

Run on 28–29 Dec 2026 with code at commit `2497cfc`, one formal run per model.

**The paper's numbers were not reproduced.** YOLOv8n-SPTS beats the YOLOv8n baseline on all four metrics on both val and test, but both models are well below Table 1, and the gain is also much smaller than reported. No original training records were found (see [Original records](#original-records)), so the paper's runs could not be compared directly.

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

With one run per model, the variation between random seeds is unknown.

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
- **These runs were not cut short.** After epoch 200, val mAP50 rose by at most 0.3 points for either model. This holds for the settings used here only.
- **The label conversion did not lose boxes.** The number of labels matches the valid annotations in every image of all three splits.
- **The 300-detections-per-image limit is not a major factor.** Only 3 of 548 val images and 7 of 1610 test-dev images contain more than 300 objects.
- **Pretrained weights did not help both models equally.** 319 of 355 items were loaded for the baseline but only 49 of 427 for SPTS. The effect on accuracy has not been measured.

#### Possible (not verified)

| Hypothesis | Why it is plausible | How to test |
|---|---|---|
| The paper used a different Ultralytics version or codebase | The paper compares against YOLOv10n, which is not in this repository's 8.0.227 code, so at least that model was run with other code | Find the original code, or repeat the baseline with another version |
| Little pretraining held back the SPTS gain | 49/427 vs 319/355 items loaded | Train both from scratch (B1, B2) |
| Batch size | Not stated in the paper. Gradients are accumulated to a nominal batch of 64 either way, so the effect may be limited | Baseline at batch 16 (A3) |
| Random variation | Only one run per model | More seeds (A2, C1) |
| The original SPTS network differs from this one | Strides and some other details are not given in the paper | Original config, or module ablation (C2) |

Fig. 6 gives one more clue: by eye, its curves end close to the Table 1 values. Table 1 may therefore come from val, since training curves are normally computed on val. Those curves are also still rising at epoch 300, while the runs here flatten after about epoch 200. This is a reading of a small figure, not a measurement.

#### Unknown

- Why the baseline is 6.63 points lower in val mAP50: **cause not determined.**
- Why the SPTS gain is +3.38 rather than +10.8 points: **cause not determined.**

### 5. Proposed control experiments (not run)

Times are estimates for the same laptop, from the measured averages of 73 s (baseline) and 172 s (SPTS) per epoch, assuming all 300 epochs. Early stopping would shorten them.

| ID | Experiment | Question | Time |
|---|---|---|---|
| A1 | Evaluate the existing `best.pt` files on val at other input sizes, and on the training split | Could a different evaluation setup give numbers near Table 1? | Under 1 h |
| A2 | Baseline, seeds 1 and 2 | How large is random variation? | 12 h |
| A3 | Baseline, batch 16 (may not fit in 8 GB; needs a one-epoch trial first) | Does batch size matter? | 6 h |
| B1 | Baseline from scratch | Effect of pretraining on the baseline | 6 h |
| B2 | SPTS from scratch | Gain when neither model is pretrained | 14 h |
| C1 | SPTS, seeds 1 and 2 | Is the SPTS gain stable? | 29 h |
| C2 | Baseline plus one module at a time: SPD-Conv, SPPFCSPC, TSFP | Which module contributes what? | 18–43 h |

Suggested order: A (about 19 h), then B (about 20 h), then C (about 47–72 h). A comes first because the baseline gap has nothing to do with the SPTS code and is cheaper to study. SPTS at batch 16 needs a GPU with more memory and is not estimated here.

Any such run would be reported in addition to the results above, not in place of them. Comparisons between settings would use val only.

### Original records

A read-only search of the author's user folder on the current computer found no original weights, `results.csv`, `args.yaml` or VisDrone training logs. The older SPTS logs in `runs/detect/train4` and `train8` used a different dataset (`PoseData`) and contain no results. The original records may be on another computer.

---

## 中文

运行时间为 2026 年 12 月 28 至 29 日，代码为 commit `2497cfc`，每个模型正式跑一次。

**本次没有复现出论文的数字。** YOLOv8n-SPTS 在 val 和 test 上的四项指标都高于 YOLOv8n 基线，但两个模型都明显低于论文表 1，提升幅度也比论文小得多。没有找到原始训练记录（见[原始记录](#原始记录)），所以无法与论文当时的运行直接比对。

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

每个模型只跑了一次，不同随机种子之间的波动未知。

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
- **不是训练提前结束造成的。** 第 200 轮以后，两个模型的 val mAP50 最多只再升 0.3 个点。这只对本次设置成立。
- **标签转换没有漏框。** 三个划分里，每张图的标签数都与有效标注数一致。
- **每图最多 300 个检测框的限制不是主要因素。** 目标超过 300 个的图，val 548 张里只有 3 张，test-dev 1610 张里只有 7 张。
- **两个模型得到的预训练权重不对等。** 基线载入 319/355 项，SPTS 只有 49/427 项。这对精度的影响还没有测过。

#### 可能原因（推测，未验证）

| 推测 | 依据 | 怎么验证 |
|---|---|---|
| 论文用了别的 Ultralytics 版本或代码 | 论文对比了 YOLOv10n，而本仓库的 8.0.227 代码里没有它，说明至少这个模型用的是别的代码 | 找到原始代码，或换版本重跑基线 |
| SPTS 载入的预训练权重少，压低了提升 | 载入 49/427 项，基线为 319/355 项 | 两个模型都从头训练（B1、B2） |
| batch 不同 | 论文未说明。但梯度都会累积到名义 batch 64，影响可能有限 | 基线改用 batch 16（A3） |
| 随机波动 | 每个模型只跑了一次 | 增加随机种子（A2、C1） |
| 原始 SPTS 网络与现在的不同 | 论文没写 stride 等细节 | 找到原始配置，或做模块消融（C2） |

论文图 6 还有一条线索：目测曲线终点与表 1 的数值接近。训练曲线通常在 val 上计算，所以表 1 可能来自 val。另外，图中曲线到第 300 轮仍在上升，而本次约第 200 轮后就基本持平。这是对一张小图的目测，不是测量结果。

#### 未知

- 基线的 val mAP50 为什么低 6.63 个点：**原因未确定。**
- SPTS 的提升为什么是 +3.38 而不是 +10.8 个点：**原因未确定。**

### 5. 对照实验方案（尚未运行）

用时按同一台笔记本估算，依据是实测平均每轮 73 秒（基线）和 172 秒（SPTS），并假设跑满 300 轮；如果早停会更短。

| 编号 | 实验 | 要回答的问题 | 用时 |
|---|---|---|---|
| A1 | 用现有 `best.pt` 在 val 上换输入尺寸评估，并在训练集上评估 | 换一种评估方式能否得到接近表 1 的数字 | 1 小时内 |
| A2 | 基线，随机种子 1 和 2 | 随机波动有多大 | 12 小时 |
| A3 | 基线，batch 16（8 GB 显存可能不够，需先试跑 1 轮） | batch 是否有影响 | 6 小时 |
| B1 | 基线从头训练 | 预训练对基线的影响 | 6 小时 |
| B2 | SPTS 从头训练 | 两者都不用预训练时的提升 | 14 小时 |
| C1 | SPTS，随机种子 1 和 2 | SPTS 的提升是否稳定 | 29 小时 |
| C2 | 基线每次只加一个模块：SPD-Conv、SPPFCSPC、TSFP | 各模块分别贡献多少 | 18–43 小时 |

建议顺序：A（约 19 小时）、B（约 20 小时）、C（约 47–72 小时）。先做 A，是因为基线的差距与 SPTS 代码无关，查起来也更省时间。SPTS 用 batch 16 需要更大显存的 GPU，这里不估算。

这些实验的结果只会作为补充报告，不会替换上面的结果。不同设置之间的比较只看 val。

### 原始记录

在作者当前电脑的用户文件夹里做了只读搜索，没有找到原始权重、`results.csv`、`args.yaml` 或 VisDrone 训练日志。`runs/detect/train4` 和 `train8` 里的旧 SPTS 日志用的是另一个数据集（`PoseData`），也没有结果。原始记录可能在另一台电脑上。
