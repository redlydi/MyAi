"""Brute checks, data curves, archive drift, unseen seeds and controlled label noise."""
import json, random
from itertools import product
from time import perf_counter
import numpy as np
from atlas import Atlas, pack
from tasks import data,WIDTH
from table import TableCSP
from neural import Net
from certify import verify


def gradients():
    rng=np.random.default_rng(42)
    rows=[]
    for kind in ['BiGRU','Transformer']:
        net=Net(kind,1,1,d=4)
        net.p={k:v.astype('float64') for k,v in net.p.items()}
        x=np.array([[1,2,3],[3,0,1]])
        y=x%2
        _,gr=net.run(x,y)
        worst=0
        for name,val in net.p.items():
            idx=np.unravel_index(abs(gr[name]).argmax(),val.shape)
            old=val[idx]
            eps=0.001 # GRU intermediate buffers use float32.
            val[idx]=old+eps
            hi=net.run(x,y)[0]
            val[idx]=old-eps
            lo=net.run(x,y)[0]
            val[idx]=old
            err=abs((hi-lo)/(2*eps)-gr[name][idx])
            worst=max(worst,err)
        assert worst<0.003,(kind,worst)
        rows.append([kind,float(worst)])
    return rows


def exhaustive():
    checks=0
    rng=random.Random(741)
    for width in [1,2]:
        for _ in range(10):
            m=Atlas(width)
            for i in range(3):
                x=tuple(rng.randrange(3) for _ in range(3))
                y=tuple(rng.randrange(1<<width) for _ in x)
                m.observe(x,y)
            for x in product(range(3),repeat=3):
                f=m.fiber(x)
                solved=set() if not f.feasible else {f.decode(a) for a in range(1<<len(f.free()))}
                brute=set()
                for y in product(range(1<<width),repeat=3):
                    legal=True
                    for a,b,u,v in zip((16,)+x,x+(16,),(0,)+y,y+(0,)):
                        row=1|(a<<1)|(b<<6)|(u<<11)|(v<<(11+width))
                        for g in m.gates(a,b):
                            space={0}
                            for r in m.bases.get(g,{}).values(): space|={t^r for t in space}
                            if g in m.bases and row not in space: legal=False;break
                        if not legal: break
                    if legal: brute.add(pack(y,width))
                assert solved==brute
                checks+=1
    return checks


def drift():
    tr,te,_=data('parity',811)
    m=Atlas(1)
    t=perf_counter()
    m.update(tr,keep=True)
    records=[]
    rng=np.random.default_rng(812)
    for n,start in [(0,0),(1,0),(7,1),(24,8)]:
        batch=[(x,tuple(map(int,rng.integers(2,size=len(x))))) for x,_ in te[start:start+n]]
        m.update(batch,keep=True)
        records.append(dict(added=n,old_exact=sum(m.predict(x)==y for x,y in tr)/len(tr),
                old_without_anchors=sum(m.fiber(x).decode()==pack(y,1) for x,y in tr)/len(tr),
                added_free_coords=sum(m.last_transport),elapsed_s=perf_counter()-t,**m.structural_counts()))
    conflict=tr[0][0],tuple(1-v for v in tr[0][1])
    try: m.update([conflict],keep=True)
    except ValueError: pass
    else: raise AssertionError('conflict')
    assert all(m.predict(x)==y for x,y in tr)
    return records


def curves():
    rows=[]
    for seed in [811,907,1013]:
        for task in ['add','compose','text','reverse','parity']:
            tr,_,te=data(task,seed)
            for n in [2,4,8,16,32,96]:
                for kind in ['Atlas2','TableCSP']:
                    if kind=='Atlas2':
                        model=Atlas(WIDTH[task])
                        model.update(tr[:n])
                    else:
                        model=TableCSP(WIDTH[task])
                        model.fit(tr[:n])
                    rows.append(dict(seed=seed,task=task,n=n,model=kind,
                                     exact=sum(model.predict(x)==y for x,y in te)/len(te)))
    return rows


def noise():
    rows=[]
    for seed in [811,907,1013]:
        tr,_,te=data('add',seed)
        for rate in [0,0.001,0.01,0.05]:
            rng=np.random.default_rng(seed)
            dirty=[(x,tuple(v^int(rng.random()<rate) for v in y)) for x,y in tr]
            model=Atlas(1)
            model.update(dirty)
            rows.append(dict(seed=seed,rate=rate,corrupted=sum(a!=b for (_,y),(_,z) in zip(tr,dirty) for a,b in zip(y,z)),
                exact=sum(model.predict(x)==y for x,y in te)/len(te),
                mean_free=np.mean([len(model.fiber(x).free()) for x,_ in te])))
    return rows

if __name__=='__main__':
    out=dict(gradients=gradients(),brute_systems=exhaustive(),archive=drift(),learning_curve=curves(),noise=noise())
    print(json.dumps(out,indent=2))
