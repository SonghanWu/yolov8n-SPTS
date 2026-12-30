"""Group A control experiments. Same training call as train.py, plus --seed; evaluates val only.

python logs/ctrl.py train --batch 8 --seed 1 [--epochs 300]
python logs/ctrl.py resume <last.pt>
python logs/ctrl.py a1
"""
import argparse
import os
import sys
import time

ROOT = r'C:\yolo'
sys.path.insert(0, ROOT)


def show(tag, m):
    print('RESULT', tag, {k: round(float(v), 4) for k, v in m.results_dict.items()}, flush=True)


if __name__ == '__main__':
    import torch

    from ultralytics import YOLO
    from ultralytics.utils.callbacks.base import default_callbacks
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['train', 'resume', 'a1'])
    p.add_argument('ckpt', nargs='?')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=300)
    a = p.parse_args()

    if a.cmd == 'a1':
        for name, d in (('base', 'train13'), ('spts', 'train12')):
            for split, sz in (('val', 640), ('val', 800), ('val', 960), ('val', 1280), ('train', 640)):
                t = time.time()
                m = YOLO(f'runs/detect/{d}/weights/best.pt').val(
                    data='VisDrone.yaml', split=split, imgsz=sz, batch=4, device=0, plots=False, name=f'a1_{name}_{split}_{sz}')
                show(f'{name} {split} {sz} {time.time() - t:.0f}s', m)
        sys.exit()

    LIMIT = 0.6 * torch.cuda.get_device_properties(0).total_memory
    st = {'n': 0}

    def reclaim(trainer):
        if torch.cuda.memory_reserved() > LIMIT:
            torch.cuda.empty_cache()
            st['n'] += 1

    def report(trainer):
        with open(os.path.join(ROOT, 'logs', 'gpu_mem_per_epoch.csv'), 'a') as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{trainer.save_dir.name},{trainer.epoch + 1},"
                    f"{torch.cuda.max_memory_allocated() / 1e9:.2f},{torch.cuda.max_memory_reserved() / 1e9:.2f},{st['n']}\n")
        torch.cuda.reset_peak_memory_stats()
        st['n'] = 0

    default_callbacks['on_train_batch_end'].append(reclaim)
    default_callbacks['on_train_epoch_end'].append(report)

    if a.cmd == 'resume':
        model = YOLO(a.ckpt)
        model.train(resume=True, data='VisDrone.yaml')
    else:
        model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
        model.load('yolov8n.pt')
        model.train(data='VisDrone.yaml', epochs=a.epochs, patience=50, imgsz=640, batch=a.batch, optimizer='SGD',
                    device='0', seed=a.seed)
    show(f'{model.trainer.save_dir.name} val', model.val(data='VisDrone.yaml', split='val', imgsz=640))
