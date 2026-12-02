import argparse
from bovine_detector.cli import export_model
p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',default=['yolo26n','yolo11n']); p.add_argument('--sizes',nargs='+',type=int,default=[416]); p.add_argument('--formats',nargs='+',default=['ncnn','onnx']); a=p.parse_args()
for m in a.models:
    for s in a.sizes:
        for f in a.formats: print(export_model(m,f,s))
