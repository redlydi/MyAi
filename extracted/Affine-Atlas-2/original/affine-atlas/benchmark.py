"""Run individual jobs in isolated processes, sequentially, with one BLAS thread."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import argparse, csv, json, pickle, platform, resource, subprocess, sys
from pathlib import Path
from time import perf_counter
from collections import Counter, defaultdict
import numpy as np
from atlas import Atlas
from neural import Net
from table import TableCSP
from tasks import TASKS, WIDTH, data

MODELS=['Atlas2','Atlas','Affine','Lookup','Local','TableCSP','BiGRU','Transformer']


class Local:
    """Majority label for a radius-one input window, with unigram backoff."""
    def __init__(self):
        self.tbl=defaultdict(Counter)
    def fit(self,rows):
        for x,y in rows:
            for i,s in enumerate(x):
                self.tbl[(s,)].update([y[i]])
                self.tbl[((16,)+x)[i:i+1]+(s,)+(x+(16,))[i+1:i+2]].update([y[i]])
    def predict(self,x):
        a,b=(16,)+x,x+(16,)
        def get(i,s):
            counts=self.tbl.get((a[i],s,b[i+1])) or self.tbl.get((s,))
            return counts.most_common(1)[0][0] if counts else 0
        return tuple(get(i,s) for i,s in enumerate(x))


def job(task,kind,seed,steps,cap):
    width=WIDTH[task]
    tr,te,long=data(task,seed)
    x,y=map(np.asarray,zip(*tr))
    t=perf_counter()
    if kind in ['Atlas2','Atlas','Affine']:
        model=Atlas(width,gated=kind!='Affine',boundary=kind=='Atlas2')
        model.update(tr,keep=task=='memory')
        pred=model.predict
        learned=(model.bases,model.archive)
        steps_used=1
    elif kind=='TableCSP':
        model=TableCSP(width)
        model.fit(tr,keep=task=='memory')
        pred=model.predict
        learned=(model.rules,model.archive)
        steps_used=1
    elif kind=='Lookup':
        model=dict(tr)
        pred=lambda s:model.get(s,(0,)*len(s))
        learned=model
        steps_used=1
    elif kind=='Local':
        model=Local()
        model.fit(tr)
        pred=model.predict
        learned=model.tbl
        steps_used=1
    else:
        model=Net(kind,width,seed)
        rng=np.random.default_rng(seed+194)
        for _ in range(steps):
            if model.step and perf_counter()-t>=cap: break
            idx=rng.integers(len(tr),size=16)
            model.train_step(x[idx],y[idx])
        steps_used=model.step
        pred=lambda s:tuple(model.run(np.array([s]))[0])
        learned=model.p
    fit=perf_counter()-t
    if isinstance(model,Atlas):
        counts=model.structural_counts()
    else:
        counts={}
    record=dict(task=task,model=kind,seed=seed,fit_s=fit,steps=steps_used,
                model_bytes=len(pickle.dumps(learned,protocol=5)),
                parameters=sum(a.size for a in model.p.values()) if isinstance(model,Net) else 0,**counts)
    for split,rows in [('id',te),('long',long)]:
        pred(rows[0][0])
        times=[]
        for _ in range(3):
            start=perf_counter()
            answers=[pred(s) for s,_ in rows]
            times.append(perf_counter()-start)
        record[split+'_qps']=len(rows)/np.median(times)
        record[split+'_exact']=sum(a==z for a,(_,z) in zip(answers,rows))/len(rows)
        record[split+'_token']=sum(sum(i==j for i,j in zip(a,z)) for a,(_,z) in zip(answers,rows) if a is not None)/sum(len(z) for _,z in rows)
        if isinstance(model,Atlas):
            fs=[model.fiber(s) for s,_ in rows]
            record[split+'_infeasible']=sum(not f.feasible for f in fs)/len(rows)
            record[split+'_unique']=sum(f.feasible and not f.free() for f in fs)/len(rows)
    record['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--one',nargs=3)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--cap',type=float,default=2)
    parser.add_argument('--seeds',type=int,nargs='+',default=[19,53,97])
    parser.add_argument('--tasks',nargs='+',default=TASKS)
    parser.add_argument('--models',nargs='+',default=MODELS)
    parser.add_argument('--out',default='results/main.csv')
    a=parser.parse_args()
    if a.one:
        task,kind,seed=a.one
        print(json.dumps(job(task,kind,int(seed),a.steps,a.cap)))
        return
    records=[]
    path=Path(a.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        for task in a.tasks:
            for kind in a.models:
                args=[sys.executable,__file__,'--one',task,kind,str(seed),'--steps',str(a.steps),'--cap',str(a.cap)]
                records.append(json.loads(subprocess.check_output(args)))
            print(seed,task,flush=True)
            with path.open('w') as f:
                w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in records))))
                w.writeheader()
                w.writerows(records)
    print(platform.platform(),np.__version__)

if __name__=='__main__': main()
