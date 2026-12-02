# SPDX-License-Identifier: AGPL-3.0-only
import csv,json,threading,time,uuid,statistics
from collections import deque
from dataclasses import asdict
from pathlib import Path
from datetime import datetime,timezone
import cv2, numpy as np, psutil,yaml
from .core import Frame,stamp
from .sources import make_source
from .detector import make_detector

class Buffer:
    def __init__(self,size,policy):
        self.q=deque(); self.size=size; self.policy=policy; self.cv=threading.Condition(); self.done=False; self.dropped=0
    def put(self,x,stop):
        with self.cv:
            while len(self.q)>=self.size and self.policy=='block' and not stop.is_set(): self.cv.wait(.1)
            if stop.is_set(): self.dropped+=1; return
            if len(self.q)>=self.size:
                self.dropped+=1
                if self.policy=='newest': return
                self.q.popleft()
            self.q.append(x); self.cv.notify_all()
    def get(self):
        with self.cv:
            while not self.q and not self.done: self.cv.wait(.1)
            if not self.q: return None
            x=self.q.popleft(); self.cv.notify_all(); return x
    def finish(self):
        with self.cv: self.done=True; self.cv.notify_all()

class VideoWriter:
    def __init__(self,path,fps): self.path=path; self.fps=fps; self.writer=None
    def write(self,img):
        if self.writer is None:
            h,w=img.shape[:2]; self.writer=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(w,h))
            if not self.writer.isOpened(): raise RuntimeError(f'Cannot write {self.path}')
        self.writer.write(img)
    def close(self):
        if self.writer is not None: self.writer.release()

def hardware():
    try: temp=float(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
    except (OSError,ValueError): temp=None
    return {'cpu_percent':psutil.cpu_percent(),'rss_mb':psutil.Process().memory_info().rss/1e6,'temperature_c':temp}

def annotate(img,ds):
    out=img.copy()
    for d in ds:
        x,y,X,Y=map(int,d.box); cv2.rectangle(out,(x,y),(X,Y),(0,220,0),2); cv2.putText(out,f'{d.name} {d.confidence:.2f}',(x,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),1)
    return out

class Pipeline:
    def __init__(self,c,source_factory=make_source,detector_factory=make_detector):
        self.c=c.validate(); self.source_factory=source_factory; self.detector_factory=detector_factory
        self.stop=threading.Event(); self.pause=threading.Event(); self.acquired=0; self.processed=0; self.displayed=0; self.error=None
        self.buffer=Buffer(c.queue_size,'block' if c.process_all or c.source=='images' else c.policy)
        self.path=Path(c.output)/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]); self.path.mkdir(parents=True)
        self.latest=None; self.summary={}
    def run(self,callback=None):
        c=self.c; src=None; worker=None; raw=None; annotated=None; csvf=None; jf=None; perf=None; lat=[]; e2e=[]; start=time.monotonic(); complete=False
        (self.path/'config.yaml').write_text(yaml.safe_dump(asdict(c)))
        try:
            cv2.setNumThreads(c.threads); detector=self.detector_factory(c)
            for _ in range(c.warmup): detector.predict(np.zeros((c.height,c.width,3),np.uint8))
            src=self.source_factory(c); start=time.monotonic()
            raw=VideoWriter(self.path/'raw_video.mp4',src.fps) if c.save_raw_video else None
            annotated=VideoWriter(self.path/'annotated_video.mp4',src.fps) if c.save_video else None
            fields=['frame_id','capture_timestamp','processing_timestamp','source_time','camera','model','backend','width','height','perspective','class_id','name','confidence','x1','y1','x2','y2','track_id']
            if c.save_csv:
                csvf=(self.path/'detections.csv').open('w',newline=''); writer=csv.DictWriter(csvf,fieldnames=fields); writer.writeheader()
            if c.save_jsonl: jf=(self.path/'detections.jsonl').open('w')
            perf=(self.path/'performance.csv').open('w',newline=''); pw=csv.DictWriter(perf,fieldnames=['frame_id','inference_ms','e2e_ms','queue','acquired','processed','dropped','cpu_percent','rss_mb','temperature_c']); pw.writeheader()
            def produce():
                try:
                    while not self.stop.is_set():
                        if c.duration and time.monotonic()-start>=c.duration: break
                        if self.pause.is_set(): time.sleep(.05); continue
                        img=src.read()
                        if img is None: break
                        wall,mono=stamp(); self.acquired+=1
                        if raw: raw.write(img)
                        if c.rotation: img=cv2.rotate(img,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[c.rotation])
                        self.buffer.put(Frame(self.acquired,img,wall,mono,getattr(src,'source_time',None)),self.stop)
                except Exception as exc: self.error=exc; self.stop.set()
                finally:
                    self.buffer.finish()
            worker=threading.Thread(target=produce,name='capture',daemon=True); worker.start()
            while True:
                f=self.buffer.get()
                if f is None: break
                if self.stop.is_set(): self.buffer.dropped+=1; continue
                t=time.monotonic(); ds=detector.predict(f.image); end=time.monotonic(); wall=time.time(); self.processed+=1
                lat.append((end-t)*1000); e2e.append((end-f.mono)*1000); h,w=f.image.shape[:2]
                for d in ds:
                    rec=dict(frame_id=f.id,capture_timestamp=f.captured,processing_timestamp=wall,source_time=f.source_time,camera=c.camera,model=c.weights or c.model,backend=c.backend,width=w,height=h,perspective=c.perspective,class_id=d.class_id,name=d.name,confidence=d.confidence,track_id=d.track_id,**dict(zip(('x1','y1','x2','y2'),d.box)))
                    if csvf: writer.writerow(rec)
                    if jf: jf.write(json.dumps(rec)+'\n')
                stats=dict(frame_id=f.id,inference_ms=lat[-1],e2e_ms=e2e[-1],queue=len(self.buffer.q),acquired=self.acquired,processed=self.processed,dropped=self.buffer.dropped,**hardware()); pw.writerow(stats)
                self.latest=(f.image,ds,stats)
                if annotated: annotated.write(annotate(f.image,ds))
                if callback: callback(f.image,ds,stats); self.displayed+=1
            if self.error: raise self.error
            complete=not self.stop.is_set()
        finally:
            self.stop.set(); self.buffer.finish()
            if worker: worker.join(timeout=5)
            if worker and worker.is_alive():
                self.error=RuntimeError('Capture thread did not stop; driver may be blocked')
            else:
                if src: src.close()
                if raw: raw.close()
            if annotated: annotated.close()
            for f in (csvf,jf,perf):
                if f: f.close()
            elapsed=max(time.monotonic()-start,1e-9)
            self.summary=dict(acquired=self.acquired,processed=self.processed,dropped=self.buffer.dropped,drop_percent=100*self.buffer.dropped/max(1,self.acquired),elapsed=elapsed,capture_fps=self.acquired/elapsed,pipeline_fps=self.processed/elapsed,inference_fps=1000*self.processed/sum(lat) if sum(lat) else 0,callback_fps=self.displayed/elapsed,mean_ms=statistics.mean(lat) if lat else None,median_ms=statistics.median(lat) if lat else None,sd_ms=statistics.stdev(lat) if len(lat)>1 else None,p95_ms=float(np.percentile(lat,95)) if lat else None,p99_ms=float(np.percentile(lat,99)) if lat else None,mean_e2e_ms=statistics.mean(e2e) if e2e else None,complete=complete and not self.error,**hardware())
            (self.path/'metadata.json').write_text(json.dumps({'config':asdict(c),'summary':self.summary,'utc':datetime.now(timezone.utc).isoformat(),'error':str(self.error) if self.error else None},indent=2))
        if self.error: raise self.error
        return self.summary
