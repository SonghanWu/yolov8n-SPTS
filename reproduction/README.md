# Files from the December 2026 re-run / 2026 年 12 月重做实验的文件

These files come from the re-run described in [REPRODUCTION.md](../REPRODUCTION.md). **They are not the paper's original weights or records**, and they do not reproduce the paper's numbers.

这些文件来自 [REPRODUCTION.md](../REPRODUCTION.md#中文) 所述的重做实验。**它们不是论文原来的权重或记录**，也没有复现出论文的数字。

## Runs / 训练记录

| Folder / 文件夹 | Model / 模型 | Seed / 种子 | Batch | Role / 用途 |
|---|---|---|---|---|
| `spts_seed0_batch8` | YOLOv8n-SPTS | 0 | 8 | Formal run / 正式结果 |
| `yolov8n_seed0_batch8` | YOLOv8n | 0 | 8 | Formal run / 正式结果 |
| `yolov8n_seed1_batch8` | YOLOv8n | 1 | 8 | Control A2 / 对照 A2 |
| `yolov8n_seed2_batch8` | YOLOv8n | 2 | 8 | Control A2 / 对照 A2 |
| `yolov8n_seed0_batch16` | YOLOv8n | 0 | 16 | Control A3 / 对照 A3 |

- `args.yaml`: all training parameters / 全部训练参数
- `results.csv`: losses and val metrics for every epoch / 每轮的损失和 val 指标
- `args_resume.yaml` (SPTS only / 仅 SPTS): parameters after resuming at epoch 10; only the model and data paths differ / 第 10 轮续训后的参数，只有模型和数据路径不同

Paths such as `C:\yolo` are from the computer used for the runs. / `C:\yolo` 等路径是当时所用电脑上的路径。

## Weights / 权重

| File / 文件 | Model / 模型 | val mAP50 | test-dev mAP50 |
|---|---|---|---|
| `weights/yolov8n-spts_visdrone_reproduction.pt` | YOLOv8n-SPTS | 38.55 | 31.03 |
| `weights/yolov8n_visdrone_reproduction.pt` | YOLOv8n | 35.17 | 28.60 |

These are the `best.pt` files of the two formal runs, stored with Git LFS. / 两次正式训练的 `best.pt`，用 Git LFS 存储。

```bash
git lfs pull
python -c "from ultralytics import YOLO; YOLO('reproduction/weights/yolov8n-spts_visdrone_reproduction.pt').val(data='VisDrone.yaml', split='val', imgsz=640)"
```

Run this from the repository root. Results can differ from the report by about 0.1 points because of the evaluation batch size. / 请在仓库根目录运行。受评估 batch 影响，结果与报告可能相差约 0.1 个点。

## Scripts / 脚本

The scripts are kept exactly as they were run. To use them elsewhere, change `ROOT = r'C:\yolo'` and create a `logs/` folder first. / 脚本保持运行时的原样。换电脑使用时，请先修改 `ROOT = r'C:\yolo'`，并新建 `logs/` 文件夹。

- `scripts/train_mem.py`: runs `train.py` while clearing idle GPU memory cache / 运行 `train.py`，同时清理闲置显存缓存
- `scripts/ctrl.py`: control experiments A1 to A3; `a1` expects the original `runs/detect/train12` and `train13` folders / 对照实验 A1 至 A3；其中 `a1` 需要原来的 `runs/detect/train12` 和 `train13` 文件夹
