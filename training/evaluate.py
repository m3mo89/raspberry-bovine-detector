import argparse,json
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--weights',required=True); p.add_argument('--data',required=True); p.add_argument('--imgsz',type=int,default=416); a=p.parse_args()
r=YOLO(a.weights,task='detect').val(data=a.data,split='test',imgsz=a.imgsz,device='cpu'); print(json.dumps({k:float(v) for k,v in r.results_dict.items()},indent=2))
