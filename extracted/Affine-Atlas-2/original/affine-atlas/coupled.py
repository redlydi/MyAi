"""Fresh hidden-basis bidirectional linear systems; token encodings do not reveal the split."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import json,sys,resource,subprocess,pickle
from pathlib import Path
from time import perf_counter
import numpy as np
from atlas import Atlas,insert,Fiber
from table import TableCSP
from neural import Net


def randmap(rng,width,translate=True):
    rows=[]
    span={}
    while len(rows)<width:
        row=int(rng.integers(1<<width))
        if insert(span,row): rows.append(row)
    bias=int(rng.integers(1<<width)) if translate else 0
    return tuple(bias ^ sum(((r & x).bit_count()%2)<<j for j,r in enumerate(rows)) for x in range(1<<width))


class World:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.left=[randmap(rng,4) for _ in range(4)]
        self.right=[randmap(rng,4) for _ in range(4)]
        self.mixing=randmap(rng,8,False)
    def mix(self,p,q): return self.mixing[p|(q<<4)]
    def label(self,x):
        p,q=0,0
        prefix,suffix=[],[]
        for s in x:
            p=self.left[s][p]
            prefix.append(p)
        for s in reversed(x):
            q=self.right[s][q]
            suffix.append(q)
        return tuple(self.mix(p,q) for p,q in zip(prefix,reversed(suffix)))
    def true_edges(self,a,b):
        if a==16:
            return [(0,self.mix(self.left[b][0],q)) for q in range(16)]
        if b==16:
            return [(self.mix(p,self.right[a][0]),0) for p in range(16)]
        return [(self.mix(p,self.right[a][q]),self.mix(self.left[b][p],q)) for p in range(16) for q in range(16)]


class Variant(Atlas):
    def __init__(self,kind):
        super().__init__(8)
        self.kind=kind
    def gates(self,a,b):
        edge=(a==16,b==16)
        if self.kind=='Pair': return ((edge,a,b),)
        if self.kind=='Right': return ((edge,'right',b),)
        return super().gates(a,b)


def certify(m,world):
    good=0
    total=0
    for a in [0,1,2,3,16]:
        for b in [0,1,2,3,16]:
            if a==b==16: continue
            basis={}
            for key in m.gates(a,b):
                for h in m.annihilators(key):
                    known=1|(a<<1)|(b<<6)
                    row=((h&known).bit_count()%2)|((h>>11)<<1)
                    insert(basis,row)
            if a==16:
                for i in range(1,9): insert(basis,1<<i)
            if b==16:
                for i in range(9,17): insert(basis,1<<i)
            f=Fiber(basis,16)
            truth=world.true_edges(a,b)
            contained=all(all((h & (1|(l<<1)|(r<<9))).bit_count()%2==0 for h in basis.values()) for l,r in truth)
            good+=bool(f.feasible and contained and len(truth)==1<<len(f.free()))
            total+=1
    return good,total


def job(kind,seed,n):
    world=World(seed)
    rng=np.random.default_rng(seed+391)
    seen=set()
    def sample(k,t):
        out=[]
        while len(out)<k:
            x=tuple(map(int,rng.integers(4,size=t)))
            if x not in seen:
                seen.add(x)
                out.append((x,world.label(x)))
        return out
    train=sample(96,12)[:n]
    test=sample(80,24)
    start=perf_counter()
    if kind in ['Atlas2','Pair','Right']:
        m=Variant(kind)
        m.update(train)
        pred=m.predict
        state=m.bases
    elif kind=='TableCSP':
        m=TableCSP(8)
        m.fit(train)
        pred=m.predict
        state=m.rules
    else:
        m=Net(kind,8,seed,bitwise=True)
        x,y=map(np.asarray,zip(*train))
        for _ in range(100000):
            if m.step and perf_counter()-start>=2: break
            idx=rng.integers(n,size=16)
            m.train_step(x[idx],y[idx])
        pred=lambda s:tuple(m.run(np.array([s]))[0])
        state=m.p
    fit=perf_counter()-start
    t=perf_counter()
    ans=[pred(x) for x,_ in test]
    seconds=perf_counter()-t
    return dict(model=kind,world=seed,n=n,exact=sum(a==y for a,(_,y) in zip(ans,test))/len(test),
                bit=sum(sum(8-(int(a1)^b1).bit_count() for a1,b1 in zip(a,y)) for a,(_,y) in zip(ans,test) if a is not None)/(len(test)*24*8),
                local_cert=certify(m,world) if isinstance(m,Atlas) else None,fit_s=fit,qps=len(test)/seconds,
                rejected=sum(a is None for a in ans),bytes=len(pickle.dumps(state,5)),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                parameters=sum(a.size for a in m.p.values()) if isinstance(m,Net) else 0)
if __name__=='__main__':
    if len(sys.argv)>1: print(json.dumps(job(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))))
    else:
        rows=[]
        for seed in [1427,1663,1877]:
            for n in [8,16,32,96]:
                for kind in ['Atlas2','Pair','Right','TableCSP','BiGRU','Transformer']:
                    if kind in ['BiGRU','Transformer'] and n!=96: continue
                    rows.append(json.loads(subprocess.check_output([sys.executable,__file__,kind,str(seed),str(n)])))
        Path('results/coupled.json').write_text(json.dumps(rows,indent=2))
