# SPDX-License-Identifier: AGPL-3.0-only
import csv,json,random,statistics,math
from pathlib import Path
import yaml
from .core import Config
from .pipeline import Pipeline

def run(path):
    spec=yaml.safe_load(Path(path).read_text()); out=Path(spec.get('output','outputs/benchmark')); out.mkdir(parents=True,exist_ok=True)
    jobs=[(i,r,t) for i,t in enumerate(spec['treatments']) for r in range(spec.get('repetitions',30))]; random.Random(spec.get('seed',42)).shuffle(jobs); rows=[]
    for i,r,t in jobs:
        c=Config(**{**spec.get('base',{}),**t,'headless':True,'process_all':True,'output':str(out/'runs')}); row={'treatment':i,'rep':r,**t}
        try:
            p=Pipeline(c); row.update(p.run()); row['session']=str(p.path); row['status']='ok'; w=c.weight_path(); row['model_bytes']=sum(x.stat().st_size for x in w.rglob('*') if x.is_file()) if w.is_dir() else w.stat().st_size
        except Exception as e: row.update(status='error',error=str(e))
        rows.append(row); (out/'results.json').write_text(json.dumps(rows,indent=2));
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    report=['# Benchmark','Only successful independent runs; approximate normal 95% CI for run means. No accuracy without labels.','| Treatment | n | FPS mean | 95% CI half-width |','|---|---:|---:|---:|']; plot=[]
    for i,t in enumerate(spec['treatments']):
        v=[r['pipeline_fps'] for r in rows if r['treatment']==i and r['status']=='ok']; n=len(v)
        if n:
            mean=statistics.mean(v); ci=1.96*statistics.stdev(v)/math.sqrt(n) if n>1 else None; report.append(f'| {i} | {n} | {mean:.3f} | {ci if ci is not None else "NA"} |'); plot.append((str(i),mean))
    (out/'report.md').write_text('\n'.join(report)+'\n')
    if plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.bar([p[0] for p in plot],[p[1] for p in plot]); plt.ylabel('Pipeline FPS'); plt.xlabel('Treatment'); plt.savefig(out/'fps.png'); plt.close()
