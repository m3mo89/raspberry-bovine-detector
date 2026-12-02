# SPDX-License-Identifier: AGPL-3.0-only
import argparse,json,signal,sys,platform,subprocess,random,shutil
from dataclasses import fields,asdict
from pathlib import Path
from .core import Config

def export_model(model,fmt,imgsz):
    from ultralytics import YOLO
    p=Path(model if model.endswith('.pt') else f'models/{model}.pt')
    if not p.exists(): raise FileNotFoundError(p)
    result=Path(YOLO(str(p)).export(format=fmt,imgsz=imgsz,device='cpu'))
    dest=p.parent/(p.stem+f'_{imgsz}'+('_ncnn_model' if fmt=='ncnn' else '.onnx'))
    if result.resolve()!=dest.resolve():
        if dest.exists(): raise FileExistsError(dest)
        result.rename(dest)
    return dest

def main(argv=None):
    p=argparse.ArgumentParser(prog='bovine-detector'); sub=p.add_subparsers(dest='command',required=True)
    for command in ('detect','gui'):
        a=sub.add_parser(command); a.add_argument('--config')
        for f in fields(Config):
            flag='--'+f.name.replace('_','-'); default=f.default
            a.add_argument(flag,default=None,action=argparse.BooleanOptionalAction) if isinstance(default,bool) else a.add_argument(flag,type=type(default),default=None)
    a=sub.add_parser('export'); a.add_argument('--model',default='yolo26n'); a.add_argument('--format',choices=['ncnn','onnx'],required=True); a.add_argument('--imgsz',type=int,default=416)
    a=sub.add_parser('benchmark'); a.add_argument('--config',required=True)
    sub.add_parser('doctor'); a=sub.add_parser('cameras'); a.add_argument('action',choices=['list'])
    args=vars(p.parse_args(argv)); cmd=args.pop('command')
    if cmd=='export': print(export_model(args['model'],args['format'],args['imgsz'])); return
    if cmd=='benchmark':
        from .benchmark import run
        run(args['config']); return
    if cmd=='doctor':
        from .pipeline import hardware
        print(json.dumps({'platform':platform.platform(),'python':sys.version,**hardware()},indent=2))
        for command in (['rpicam-hello','--list-cameras'],['vcgencmd','get_throttled']):
            if shutil.which(command[0]): subprocess.run(command,check=False)
        return
    if cmd=='cameras':
        try:
            from picamera2 import Picamera2
            print(json.dumps(Picamera2.global_camera_info(),default=str,indent=2))
        except ImportError: print('Picamera2 not installed')
        print('USB:',list(Path('/dev').glob('video*'))); return
    c=Config.load(args.pop('config'),**args)
    if cmd=='gui':
        from .gui import launch
        launch(c); return
    from .pipeline import Pipeline,annotate
    pipe=Pipeline(c)
    def stop(*_): pipe.stop.set()
    signal.signal(signal.SIGINT,stop); signal.signal(signal.SIGTERM,stop)
    cb=None
    if not c.headless:
        import cv2
        def cb(img,ds,stats):
            cv2.imshow('Bovine detector',annotate(img,ds));
            if cv2.waitKey(1)&255 in (27,ord('q')): stop()
    try: print(json.dumps(pipe.run(cb),indent=2))
    finally:
        if not c.headless: cv2.destroyAllWindows()
    print(pipe.path)

if __name__=='__main__': main()
