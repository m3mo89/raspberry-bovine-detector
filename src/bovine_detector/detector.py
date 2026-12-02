# SPDX-License-Identifier: AGPL-3.0-only
import os
from .core import Detection,class_ids

class YoloDetector:
    def __init__(self,c):
        os.environ.setdefault('YOLO_AUTOINSTALL','false')
        os.environ.setdefault('OMP_NUM_THREADS',str(c.threads))
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(c.threads)
        self.c=c; p=c.weight_path()
        if not p.exists(): raise FileNotFoundError(f'{p}: run download/export first')
        if (c.backend=='ncnn' and not p.is_dir()) or (c.backend!='ncnn' and p.suffix != {'onnx':'.onnx','pytorch':'.pt'}[c.backend]): raise ValueError('Weights/backend mismatch')
        self.model=YOLO(str(p.resolve()),task='detect')
    def predict(self,image):
        c=self.c
        result=self.model.predict(image,imgsz=c.imgsz,conf=c.conf,iou=c.iou,device='cpu',verbose=False)[0]
        ids=class_ids(result.names,c.classes)
        if not ids: raise ValueError(f'No bovine label in {result.names}; configure classes')
        out=[]; h,w=image.shape[:2]
        for b,k,s in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
            if int(k) in ids:
                x1,y1,x2,y2=b; box=(max(0,min(w,x1)),max(0,min(h,y1)),max(0,min(w,x2)),max(0,min(h,y2)))
                if box[2]>box[0] and box[3]>box[1]: out.append(Detection(box,int(k),result.names[int(k)],float(s)))
        return out

def make_detector(c): return YoloDetector(c)
