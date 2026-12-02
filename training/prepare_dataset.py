"""Convert COCO bounding boxes to one-class YOLO labels, preserving empty images."""
import argparse,json,shutil
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--coco',required=True); p.add_argument('--images',required=True); p.add_argument('--out',required=True); a=p.parse_args(); data=json.loads(Path(a.coco).read_text()); out=Path(a.out); (out/'images').mkdir(parents=True,exist_ok=True); (out/'labels').mkdir(exist_ok=True)
ids={c['id'] for c in data['categories'] if c['name'].lower() in ('cow','bovine','bovino','cattle','vaca')}
if not ids: raise ValueError('No bovine category')
for im in data['images']:
    src=Path(a.images)/im['file_name']; name=f'{im["id"]}_{src.name}'; shutil.copy2(src,out/'images'/name); rows=[]
    for ann in data['annotations']:
        if ann['image_id']!=im['id'] or ann['category_id'] not in ids or ann.get('iscrowd'): continue
        x,y,w,h=ann['bbox']; W,H=im['width'],im['height']; X=min(W,x+w); Y=min(H,y+h); x=max(0,x); y=max(0,y)
        if X>x and Y>y: rows.append(f'0 {(x+X)/2/W:.8f} {(y+Y)/2/H:.8f} {(X-x)/W:.8f} {(Y-y)/H:.8f}')
    (out/'labels'/Path(name).with_suffix('.txt')).write_text('\n'.join(rows))
