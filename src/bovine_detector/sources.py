# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import time
import cv2

class CVSource:
    def __init__(self,c):
        target=c.input if c.source=='video' else int(c.camera) if c.camera.isdigit() else c.camera
        self.cap=cv2.VideoCapture(target)
        if not self.cap.isOpened():
            self.cap.release(); raise RuntimeError(f'Cannot open {target}')
        if c.source=='usb':
            for prop,val in [(cv2.CAP_PROP_FRAME_WIDTH,c.width),(cv2.CAP_PROP_FRAME_HEIGHT,c.height),(cv2.CAP_PROP_FPS,c.fps)]: self.cap.set(prop,val)
        self.fps=self.cap.get(cv2.CAP_PROP_FPS) or c.fps
        self.file=c.source=='video'; self.pace=self.file and not c.process_all
        self.next=time.monotonic(); self.source_time=None
    def read(self):
        if self.pace:
            time.sleep(max(0,self.next-time.monotonic())); self.next=max(self.next+1/self.fps,time.monotonic())
        ok,img=self.cap.read()
        if self.file: self.source_time=self.cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        elif not ok: raise RuntimeError('USB camera read failed')
        return img if ok else None
    def close(self): self.cap.release()

class CSI:
    def __init__(self,c):
        from picamera2 import Picamera2
        self.cam=Picamera2(int(c.camera)); self.fps=c.fps
        try:
            cfg=self.cam.create_video_configuration(main={'size':(c.width,c.height),'format':'RGB888'},controls={'FrameRate':c.fps})
            self.cam.configure(cfg); self.cam.start()
        except BaseException:
            self.cam.close(); raise
    def read(self): return self.cam.capture_array('main') # RGB888 is BGR byte order in Picamera2
    def close(self):
        try: self.cam.stop()
        finally: self.cam.close()

class Images:
    def __init__(self,c):
        p=Path(c.input); self.fps=c.fps
        self.files=iter(sorted(x for x in p.iterdir() if x.suffix.lower() in ('.jpg','.jpeg','.png','.bmp')) if p.is_dir() else [p])
    def read(self):
        p=next(self.files,None)
        if p is None: return None
        img=cv2.imread(str(p))
        if img is None: raise RuntimeError(f'Unreadable image {p}')
        return img
    def close(self): pass

def make_source(c):
    return {'csi':CSI,'usb':CVSource,'video':CVSource,'images':Images}[c.source](c)
