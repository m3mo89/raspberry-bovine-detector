import argparse,hashlib,collections,json
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('root'); a=p.parse_args(); root=Path(a.root); errors=[]; hashes={}; counts=collections.Counter()
for img in root.rglob('*'):
    if img.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp') or 'images' not in img.parts: continue
    parts=list(img.parts); parts[parts.index('images')]='labels'; label=Path(*parts).with_suffix('.txt'); digest=hashlib.sha256(img.read_bytes()).hexdigest()
    if digest in hashes: errors.append(f'duplicate: {img} / {hashes[digest]}')
    hashes[digest]=str(img)
    if not label.exists(): errors.append(f'missing label: {label}'); continue
    rows=label.read_text().splitlines(); counts[len(rows)]+=1
    for line in rows:
        try:
            k,x,y,w,h=map(float,line.split()); assert k==0 and w>0 and h>0 and x-w/2>=-1e-6 and y-h/2>=-1e-6 and x+w/2<=1+1e-6 and y+h/2<=1+1e-6
        except (ValueError,AssertionError): errors.append(f'invalid: {label}: {line}')
print(json.dumps({'images':len(hashes),'objects_per_image':dict(counts),'errors':errors},indent=2)); raise SystemExit(bool(errors))
