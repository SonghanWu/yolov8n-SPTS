# coding:utf-8
"""Train and evaluate YOLOv8n-SPTS on VisDrone2019-DET with the settings given in the paper.

python train.py                                                      # YOLOv8n-SPTS
python train.py --model ultralytics/cfg/models/v8/yolov8n.yaml       # YOLOv8n baseline, same settings
"""
import argparse

from ultralytics import YOLO

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='ultralytics/cfg/models/v8/yolov8_SPTS.yaml')
    p.add_argument('--weights', default='yolov8n.pt', help="COCO weights to initialise from, '' for from scratch")
    p.add_argument('--data', default='VisDrone.yaml', help='downloaded automatically on first use')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default=None)
    a = p.parse_args()

    model = YOLO(a.model)
    if a.weights:
        model.load(a.weights)
    # Paper: 640x640, 300 epochs, early stopping at 50, SGD, everything else default
    model.train(data=a.data, epochs=a.epochs, patience=50, imgsz=640, batch=a.batch, optimizer='SGD', device=a.device)
    for split in ('val', 'test'):
        m = model.val(data=a.data, split=split, imgsz=640)
        print(split, {k: round(float(v), 4) for k, v in m.results_dict.items()})
