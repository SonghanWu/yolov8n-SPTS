# YOLOv8n-SPTS

Code for the paper **"Traffic Scene Small Target Detection Method Based on YOLOv8n-SPTS Model for Autonomous Driving"** ([PDF](./Traffic%20Scene%20Small%20Target%20Detection%20Method%20Based%20on%20YOLOv8n-SPTS%20Model%20for%20Autonomous%20Driving.pdf)). Based on Ultralytics YOLOv8 8.0.227.

[English](#english) | [中文](#中文)

## English

### Architecture

Config: [`yolov8_SPTS.yaml`](ultralytics/cfg/models/v8/yolov8_SPTS.yaml)

| Part | Change from YOLOv8n | Code |
|---|---|---|
| Backbone | 4 SPD-Conv layers (space-to-depth + non-strided conv) | `SPDConv` in `ultralytics/nn/modules/conv.py` |
| Pooling | SPPF replaced with SPPFCSPC | `ultralytics/nn/SPPFCSPC.py` |
| Neck / head (TSFP) | 160×160 head added, 20×20 head removed | `yolov8_SPTS.yaml` |

### Training

```bash
git clone https://github.com/SonghanWu/yolov8n-SPTS.git && cd yolov8n-SPTS
pip install -r requirements.txt
# --batch 8 is what the Dec 2026 re-run used; the paper does not state a batch size
python train.py --batch 8                                                  # YOLOv8n-SPTS on VisDrone2019-DET
python train.py --batch 8 --model ultralytics/cfg/models/v8/yolov8n.yaml   # YOLOv8n baseline
```

### Status

- **Author's statement:** The author states that the results in the paper were correct at the time. The re-run used a different environment and gave different numbers. In the re-run, YOLOv8n-SPTS still improves on YOLOv8n, with mAP50 higher by 3.38 points on val and 2.43 points on test-dev, a smaller gain than in the paper. The original parameters are being requested from the original laboratory, and a comparison will be added once they are available.
- **Experiments redone (Dec 2026); the paper's numbers were not reproduced.** Because the original experiment records and parameters are not currently at hand, the experiments were redone, and the results differ from the paper. The hardware and software are different, and the code may differ from what was used for the paper. On VisDrone val, mAP50 was 38.6% for YOLOv8n-SPTS (paper: 52.6%) and 35.2% for the YOLOv8n baseline (paper: 41.8%). On test-dev it was 31.0% and 28.6%. With both models trained under the same settings, YOLOv8n-SPTS still improves on YOLOv8n: mAP50 is 3.38 points higher on val and 2.43 points higher on test-dev. This is much less than the 10.8 points in the paper. YOLOv8n-SPTS was run with one random seed only. The cause of the gap to the paper has not been determined. See [REPRODUCTION.md](REPRODUCTION.md) for full results, settings and analysis.
- Weights, training parameters and per-epoch metrics from the re-run are in [`reproduction/`](reproduction/README.md). They are not the paper's original weights.
- **Correction (Dec 2026):** earlier versions of this repository had a config and `SPDConv` / `SPPFCSPC` modules that did not match the paper. The files in `models/` were official Ultralytics checkpoints, not YOLOv8n-SPTS weights, and the README's demo images and training results did not come from YOLOv8n-SPTS on VisDrone. These have been fixed or removed. Please do not use the earlier files for comparison.
- `runs/detect/` holds logs from other experiments, not the paper's.

## 中文

### 网络结构

配置文件：[`yolov8_SPTS.yaml`](ultralytics/cfg/models/v8/yolov8_SPTS.yaml)

| 部分 | 相对 YOLOv8n 的改动 | 代码 |
|---|---|---|
| Backbone | 4 个 SPD-Conv（space-to-depth + 无步长卷积） | `ultralytics/nn/modules/conv.py` 中的 `SPDConv` |
| 池化 | SPPF 换成 SPPFCSPC | `ultralytics/nn/SPPFCSPC.py` |
| Neck / Head（TSFP） | 增加 160×160 检测头，去掉 20×20 检测头 | `yolov8_SPTS.yaml` |

### 训练

命令见上方英文部分。`train.py` 使用论文中的设置：640×640、300 epochs、早停 50、SGD。论文没有说明 batch，命令中的 `--batch 8` 是 2026 年 12 月重做实验时用的值。

### 当前状态

- **作者声明：** 作者表示，论文结果在当时是正确的。这次重做的环境与当时不同，得到的数字也不同。重做实验中，YOLOv8n-SPTS 相对 YOLOv8n 仍有提升，mAP50 在 val 上高 3.38 个百分点，在 test-dev 上高 2.43 个百分点，提升幅度小于论文。目前正在向原实验室索要当时的参数，拿到后会补充对比结果。
- **重做了实验，没有复现出论文的数字（2026 年 12 月）。** 由于目前手头没有原始实验记录和参数，我们重做了实验，结果与论文不同。这次的设备和软件环境与当时不同，代码也可能与当时不同。在 VisDrone val 上，YOLOv8n-SPTS 的 mAP50 为 38.6%（论文 52.6%），YOLOv8n 基线为 35.2%（论文 41.8%）；在 test-dev 上分别为 31.0% 和 28.6%。在相同的训练设置下，YOLOv8n-SPTS 相对 YOLOv8n 仍有提升：mAP50 在 val 上高 3.38 个百分点，在 test-dev 上高 2.43 个百分点，明显小于论文中的 10.8 个百分点。YOLOv8n-SPTS 只跑了一个随机种子。与论文差距的原因尚未确定。完整结果、设置和分析见 [REPRODUCTION.md](REPRODUCTION.md#中文)。
- 重做实验的权重、训练参数和每轮指标在 [`reproduction/`](reproduction/README.md)。它们不是论文原来的权重。
- **更正（2026 年 12 月）：** 本仓库早期版本的配置及 `SPDConv` / `SPPFCSPC` 实现与论文不一致；`models/` 中的文件是 Ultralytics 官方权重，不是 YOLOv8n-SPTS 权重；README 中的演示图和训练结果也不是 YOLOv8n-SPTS 在 VisDrone 上的结果。以上内容已修正或移除，请勿使用早期文件做对比。
- `runs/detect/` 是其他实验的日志，与论文无关。

## License

AGPL-3.0, following [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
