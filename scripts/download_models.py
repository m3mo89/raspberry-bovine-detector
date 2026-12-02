"""Explicit online preparation; run from repository root."""
import argparse,shutil
from pathlib import Path
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',default=['yolo26n','yolo11n'],choices=['yolo26n','yolo26s','yolo11n','yolo11s']); a=p.parse_args()
Path('models').mkdir(exist_ok=True)
for name in a.models:
    dest=Path('models')/(name+'.pt')
    if not dest.exists():
        m=YOLO(name+'.pt'); shutil.copy2(m.ckpt_path,dest)
    print(dest)
