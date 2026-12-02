"""Manifest CSV: image,label,group,perspective. Group is independent video/session (or site/animal)."""
import argparse,csv,random,shutil,collections,yaml
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); out=Path(a.out).resolve(); rows=list(csv.DictReader(open(a.manifest))); groups=sorted({r['group'] for r in rows}); random.Random(a.seed).shuffle(groups)
if len(groups)<3 or '' in groups: raise ValueError('At least three nonempty independent groups required')
n=len(groups); nval=max(1,round(n*.15)); ntest=max(1,round(n*.15)); mapping={g:('val' if i<nval else 'test' if i<nval+ntest else 'train') for i,g in enumerate(groups)}; stats=collections.Counter()
if out.exists() and any(out.iterdir()): raise ValueError('Output must be empty')
for i,r in enumerate(rows):
    split=mapping[r['group']]; im=Path(r['image']); lab=Path(r['label']); name=f'{i}_{im.stem}'; dst=out/'images'/split; dst.mkdir(parents=True,exist_ok=True); ld=out/'labels'/split; ld.mkdir(parents=True,exist_ok=True); shutil.copy2(im,dst/(name+im.suffix)); shutil.copy2(lab,ld/(name+'.txt')); stats[(split,r.get('perspective','unknown'))]+=1
(out/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(out),train='images/train',val='images/val',test='images/test',names={0:'cow'}))); (out/'groups.yaml').write_text(yaml.safe_dump(mapping)); print(dict(stats))
