# SPDX-License-Identifier: AGPL-3.0-only
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol
import time
import yaml
import numpy as np

@dataclass
class Config:
    source: str = 'csi'
    input: str = ''
    camera: str = '0'
    model: str = 'yolo26n'
    backend: str = 'ncnn'
    weights: str = ''
    imgsz: int = 416
    width: int = 1280
    height: int = 720
    fps: float = 15
    conf: float = .4
    iou: float = .7
    queue_size: int = 2
    policy: str = 'oldest'
    process_all: bool = False
    headless: bool = False
    duration: float = 0
    rotation: int = 0
    perspective: str = 'unknown'
    camera_height: float = 0
    inclination: float = 0
    lighting: str = 'unknown'
    site: str = 'anonymous'
    output: str = 'outputs'
    save_csv: bool = False
    save_jsonl: bool = False
    save_video: bool = False
    save_raw_video: bool = False
    classes: str = 'cow,bovine,bovino,cattle,vaca'
    threads: int = 4
    warmup: int = 0
    def validate(self):
        if self.source not in ('csi','usb','video','images'): raise ValueError('Invalid source')
        if self.backend not in ('ncnn','onnx','pytorch'): raise ValueError('Invalid backend')
        if self.model not in ('yolo26n','yolo26s','yolo11n','yolo11s'): raise ValueError('Invalid model')
        if self.imgsz not in (320,416,480,640): raise ValueError('Invalid imgsz')
        if not 0 <= self.conf <= 1 or not 0 <= self.iou <= 1: raise ValueError('Invalid threshold')
        if min(self.width,self.height,self.fps,self.queue_size,self.threads)<=0 or self.duration<0 or self.warmup<0: raise ValueError('Invalid numeric setting')
        if self.rotation not in (0,90,180,270) or self.policy not in ('oldest','newest','block'): raise ValueError('Invalid rotation/policy')
        if self.source in ('video','images') and not self.input: raise ValueError('Input required')
        if self.process_all and self.source not in ('video','images'): raise ValueError('process_all requires file input')
        return self
    @classmethod
    def load(cls,path=None,**overrides):
        data=yaml.safe_load(Path(path).read_text()) if path else {}
        return cls(**{**(data or {}),**{k:v for k,v in overrides.items() if v is not None}}).validate()
    def weight_path(self):
        suffix={'pytorch':'.pt','onnx':f'_{self.imgsz}.onnx','ncnn':f'_{self.imgsz}_ncnn_model'}[self.backend]
        return Path(self.weights or f'models/{self.model}{suffix}')

@dataclass
class Frame:
    id: int
    image: np.ndarray
    captured: float
    mono: float
    source_time: float | None = None

@dataclass
class Detection:
    box: tuple[float,float,float,float]
    class_id: int
    name: str
    confidence: float
    track_id: int | None = None

class Source(Protocol):
    fps: float
    def read(self): ...
    def close(self): ...

class Detector(Protocol):
    def predict(self,image: np.ndarray) -> list[Detection]: ...

def class_ids(names, accepted):
    labels={s.strip().casefold() for s in accepted.split(',')}
    items=names.items() if isinstance(names,dict) else enumerate(names)
    return [int(i) for i,n in items if str(n).casefold() in labels]

def stamp():
    return time.time(),time.monotonic()
