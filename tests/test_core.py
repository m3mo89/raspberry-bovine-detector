import threading,json
import numpy as np
import pytest
from bovine_detector.core import Config,Detection,class_ids
from bovine_detector.pipeline import Buffer,Pipeline

def test_config():
    assert Config().validate().weight_path().name=='yolo26n_416_ncnn_model'
    with pytest.raises(ValueError): Config(imgsz=123).validate()

def test_class(): assert class_ids({3:'dog',17:'cow'},'cow')==[17]
@pytest.mark.parametrize('policy,expected',[('oldest',2),('newest',1)])
def test_buffer(policy,expected):
    b=Buffer(1,policy); s=threading.Event(); b.put(1,s); b.put(2,s); b.finish(); assert b.get()==expected; assert b.get() is None; assert b.dropped==1
class FakeSource:
    fps=10
    def __init__(self,c): self.n=0; self.closed=False
    def read(self):
        self.n+=1
        return np.zeros((48,64,3),np.uint8) if self.n<=10 else None
    def close(self): self.closed=True
class FakeDetector:
    def __init__(self,c): pass
    def predict(self,img): return [Detection((1,2,30,40),0,'cow',.9)]
def test_pipeline(tmp_path):
    c=Config(source='video',input='fake',process_all=True,headless=True,output=str(tmp_path),save_csv=True,save_jsonl=True)
    p=Pipeline(c,FakeSource,FakeDetector); s=p.run(); assert s['processed']==s['acquired']==10; assert s['dropped']==0; assert s['complete']; assert len((p.path/'detections.jsonl').read_text().splitlines())==10; assert not any(t.name=='capture' for t in threading.enumerate()); assert json.loads((p.path/'metadata.json').read_text())['summary']['complete']
def test_failure(tmp_path):
    class Broken(FakeDetector):
        def predict(self,img): raise RuntimeError('bad')
    p=Pipeline(Config(source='video',input='fake',process_all=True,output=str(tmp_path)),FakeSource,Broken)
    with pytest.raises(RuntimeError): p.run()
    assert not any(t.name=='capture' for t in threading.enumerate())

def test_video_file(tmp_path):
    import cv2
    path=tmp_path/'input.avi'; writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    if not writer.isOpened(): pytest.skip('MJPG unavailable')
    for _ in range(8): writer.write(np.zeros((48,64,3),np.uint8))
    writer.release()
    p=Pipeline(Config(source='video',input=str(path),process_all=True,headless=True,output=str(tmp_path),save_raw_video=True,save_video=True),detector_factory=FakeDetector)
    s=p.run(); assert s['processed']==8 and s['dropped']==0
    assert (p.path/'raw_video.mp4').stat().st_size>0
    assert (p.path/'annotated_video.mp4').stat().st_size>0
