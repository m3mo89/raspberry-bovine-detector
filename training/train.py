import argparse,yaml
from pathlib import Path
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--data',required=True); p.add_argument('--config',default='configs/training.yaml'); p.add_argument('--device',default='cpu'); a=p.parse_args()
YOLO(a.model).train(data=a.data,device=a.device,**yaml.safe_load(Path(a.config).read_text()))
