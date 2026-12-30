"""Run train.py unchanged, or resume a run, while releasing idle cached GPU memory between batches.

python logs/train_mem.py --resume <last.pt>     # resume, then evaluate val and test exactly as train.py does
python logs/train_mem.py <train.py args...>     # fresh run through train.py
Only the PyTorch cache is touched: no hyperparameter, data, model or evaluation change.
"""
import os
import runpy
import sys
import time

ROOT = r'C:\yolo'
sys.path.insert(0, ROOT)

if __name__ == '__main__':
    import torch

    from ultralytics import YOLO
    from ultralytics.utils.callbacks.base import default_callbacks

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

    if sys.argv[1] == '--resume':
        model = YOLO(sys.argv[2])
        model.train(resume=True, data='VisDrone.yaml')
        for split in ('val', 'test'):
            m = model.val(data='VisDrone.yaml', split=split, imgsz=640)
            print(split, {k: round(float(v), 4) for k, v in m.results_dict.items()})
    else:
        sys.argv = ['train.py'] + sys.argv[1:]
        runpy.run_path(os.path.join(ROOT, 'train.py'), run_name='__main__')
