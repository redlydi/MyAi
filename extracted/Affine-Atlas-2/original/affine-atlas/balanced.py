"""Balanced exact composition for the same inference relation. Canonical choice can differ."""
from dataclasses import dataclass
from time import perf_counter
from statistics import median
import json
from atlas import Atlas,insert,complete
from tasks import data
import numpy as np


@dataclass
class Segment:
    relation: tuple
    bridge: dict | None=None
    children: tuple | None=None


def compose(left,right,width):
    mask=(1<<width)-1
    basis={}
    for h in left.relation:
        u=(h>>1)&mask
        w=h>>(1+width)
        insert(basis,(h&1)|(u<<1)|(w<<(1+2*width)))
    for h in right.relation:
        w=(h>>1)&mask
        v=h>>(1+width)
        insert(basis,(h&1)|(v<<(1+width))|(w<<(1+2*width)))
    boundary=1+2*width
    relation=tuple(r for p,r in basis.items() if p<boundary)
    bridge={p:r for p,r in basis.items() if p>=boundary}
    return Segment(relation,bridge,(left,right))


def solve(model,x):
    width=model.width
    level=[]
    for a,b in model.edges(x):
        known=1|(a<<1)|(b<<6)
        basis={}
        for g in model.gates(a,b):
            for h in model.annihilators(g):
                insert(basis,((known&h).bit_count()%2)|((h>>11)<<1))
        level.append(Segment(tuple(basis.values())))
    while len(level)>1:
        level=[compose(level[i],level[i+1],width) if i+1<len(level) else level[i] for i in range(0,len(level),2)]
    root=level[0]
    if any(h&1 for h in root.relation): return None
    symbols=[]
    def visit(node,u,v):
        if node.children is None: return
        word=complete(node.bridge,1|(u<<1)|(v<<(1+width)))
        mid=word>>(1+2*width)
        visit(node.children[0],u,mid)
        symbols.append(mid)
        visit(node.children[1],mid,v)
    visit(root,0,0)
    return tuple(symbols)


if __name__=='__main__':
    m=Atlas(1)
    m.update(data('add',19)[0])
    rows=[]
    for t in [12,48,192,768,3072]:
        x=tuple(map(int,np.random.default_rng(99).integers(4,size=t)))
        value=sum((s&1)<<j for j,s in enumerate(x))+sum((s>>1)<<j for j,s in enumerate(x))
        truth=tuple((value>>j)&1 for j in range(t))
        record={'length':t}
        for name,f in [('monolithic',m.predict),('balanced',lambda s:solve(m,s))]:
            times=[]
            for _ in range(5):
                begin=perf_counter()
                assert f(x)==truth
                times.append(perf_counter()-begin)
            record[name+'_ms']=median(times)*1000
        rows.append(record)
    print(json.dumps(rows,indent=2))
