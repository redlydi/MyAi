"""Fixed-length continuation of genuine CPython docstrings. Frozen splits are shipped."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import ast, csv, json, re, sys, sysconfig, subprocess, resource, pickle
from collections import defaultdict, Counter
from pathlib import Path
from time import perf_counter
import numpy as np
from neural import Net
from atlas import Atlas
from table import TableCSP
ROOT=Path(__file__).parent
DATA=ROOT/'corpus.json'
GROUPS=[['argparse','pathlib','statistics','difflib','calendar','shutil','inspect','pydoc','dataclasses','textwrap'],
        ['tarfile','zipfile','configparser','ipaddress','fractions','enum']]


def snapshot():
    folder=Path(sysconfig.get_path('stdlib'))
    taken=set()
    splits=[]
    for group,n in zip(GROUPS,[512,128]):
        candidates=[]
        for name in group:
            path=folder/(name+'.py')
            if not path.exists(): path=folder/name/'__init__.py'
            mod=ast.parse(path.read_text())
            for node in ast.walk(mod):
                if not isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)): continue
                doc=ast.get_docstring(node)
                if not doc: continue
                for sent in re.findall(r'[A-Za-z][A-Za-z ,]{19,}',doc):
                    sent=' '.join(sent.lower().split())
                    for i in range(0,len(sent)-15,17):
                        part=sent[i:i+16]
                        if part[:12] not in taken:
                            candidates.append((name,part))
                            taken.add(part[:12])
        rng=np.random.default_rng(411)
        rng.shuffle(candidates)
        if len(candidates)<n: raise RuntimeError(len(candidates))
        splits.append(candidates[:n])
    DATA.write_text(json.dumps(splits,indent=1))


def nibbles(s):
    return tuple(n for b in s.encode('ascii') for n in (b>>4,b&15))

def unpair(v):
    if v is None: return None
    return bytes(16*a+b for a,b in zip(v[::2],v[1::2]))

def worker(kind,seed):
    tr,te=json.loads(DATA.read_text())
    def row(s):
        return nibbles(s[:12])+(0,)*8,nibbles(s)
    train=[row(s) for _,s in tr]
    t=perf_counter()
    if kind=='4gram':
        model=defaultdict(Counter)
        for _,s in tr:
            for i,ch in enumerate(s):
                for k in range(min(i,3)+1):
                    model[s[i-k:i]][ch]+=1
        def pred(s):
            p=s
            for _ in range(4):
                opts=next(model[p[len(p)-k:]] for k in range(3,-1,-1) if p[len(p)-k:] in model)
                p+=opts.most_common(1)[0][0]
            return p[-4:].encode('ascii')
        state=model
    elif kind=='Atlas2':
        model=Atlas(4)
        model.update(train)
        pred=lambda s:unpair(model.predict(nibbles(s)+(0,)*8))
        state=model.bases
    elif kind=='TableCSP':
        model=TableCSP(4)
        model.fit(train)
        pred=lambda s:unpair(model.predict(nibbles(s)+(0,)*8))
        state=model.rules
    else:
        model=Net(kind,4,seed)
        rng=np.random.default_rng(seed)
        x,y=map(np.asarray,zip(*train))
        for _ in range(512):
            if model.step and perf_counter()-t>2: break
            idx=rng.integers(len(x),size=16)
            model.train_step(x[idx],y[idx])
        pred=lambda s:unpair(model.run(np.array([nibbles(s)+(0,)*8]))[0])
        state=model.p
    fit=perf_counter()-t
    t=perf_counter()
    pairs=[(s, pred(s[:12])) for _,s in te]
    qps=len(te)/(perf_counter()-t)
    suffixes=[b'' if p is None else p[-4:] for s,p in pairs]
    metrics=dict(model=kind,seed=seed,fit_s=fit,qps=qps,bytes=len(pickle.dumps(state,5)),
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 exact=sum(s[-4:].encode()==p for (s,_),p in zip(te_as_text(te),suffixes))/len(te),
                 char=sum(sum(a==b for a,b in zip(s[-4:].encode(),p)) for (s,_),p in zip(te_as_text(te),suffixes))/(4*len(te)),
                 rejected=sum(p is None for _,p in pairs),example=[pairs[0][0],list(suffixes[0])])
    print(json.dumps(metrics))

def te_as_text(rows): return [(s,module) for module,s in rows]

if __name__=='__main__':
    if '--snapshot' in sys.argv: snapshot()
    elif len(sys.argv)>1: worker(sys.argv[1],int(sys.argv[2]))
    else:
        results=[]
        for seed in [19,53,97]:
            for kind in ['Atlas2','TableCSP','4gram','BiGRU','Transformer']:
                results.append(json.loads(subprocess.check_output([sys.executable,__file__,kind,str(seed)])))
        (ROOT/'results'/'natural.json').write_text(json.dumps(results,indent=2))
