"""Finite-state inclusion in both directions. Witnesses are input and candidate output."""
from collections import deque
from functools import lru_cache
import json
from atlas import Atlas
from tasks import WIDTH,data


def step(task,state,s):
    if task=='add':
        v=(s&1)+(s>>1)+state
        return v>>1,v&1
    if task in ('parity','suffix'): state^=s
    if task=='logic': state=int(s==2 or (s==1 and state))
    if task=='compose':
        if s==0: state^=1
        if s==1: state=(state>>1)|((state&1)<<1)
        if s==2: state^=(state&1)<<1
        if s==3: state^=2
    return state,state


def verify(model,task):
    alphabet={'add':4,'compose':4,'logic':3,'parity':2,'suffix':2}[task]
    width=model.width
    @lru_cache(None)
    def allows(a,b,u,v):
        if task=='suffix': a,b,u,v=b,a,v,u
        row=1|(a<<1)|(b<<6)|(u<<11)|(v<<(11+width))
        # Direct membership in training span, independent of the dual decoder.
        for key in model.gates(a,b):
            basis=model.bases.get(key)
            if basis is None: continue
            r=row
            while r and r.bit_length()-1 in basis:
                r^=basis[r.bit_length()-1]
            if r: return False
        return True
    stats={}
    for mode in ['completeness','soundness']:
        initial=(16,0,0,False)
        q=deque([initial])
        parent={initial:None}
        transitions=0
        def path(state):
            xs,ys=[],[]
            while parent[state] is not None:
                state,x,y=parent[state]
                xs.append(x)
                ys.append(y)
            if task!='suffix': xs.reverse(); ys.reverse()
            return xs,ys
        while q:
            node=q.popleft()
            a,u,state,wrong=node
            if a!=16:
                end=allows(a,16,u,0)
                if (mode=='completeness' and not end) or (mode=='soundness' and wrong and end):
                    return dict(ok=False,failure=mode,witness=path(node))
            for b in range(alphabet):
                nxt,truth=step(task,state,b)
                for v in ([truth] if mode=='completeness' else range(1<<width)):
                    transitions+=1
                    allowed=allows(a,b,u,v)
                    if mode=='completeness' and not allowed:
                        xs,ys=path(node)
                        if task=='suffix': xs.insert(0,b); ys.insert(0,v)
                        else: xs.append(b); ys.append(v)
                        return dict(ok=False,failure=mode,witness=[xs,ys])
                    if not allowed: continue
                    target=(b,v,nxt,wrong or v!=truth)
                    if target not in parent:
                        parent[target]=(node,b,v)
                        q.append(target)
        stats[mode]=[len(parent),transitions]
    return dict(ok=True,**stats)


if __name__=='__main__':
    rows=[]
    for seed in [19,53,97,811]:
        for task in ['add','compose','logic','parity','suffix']:
            for boundary in [False,True]:
                m=Atlas(WIDTH[task],boundary=boundary)
                m.update(data(task,seed)[0])
                rows.append(dict(seed=seed,task=task,boundary=boundary,**verify(m,task)))
    print(json.dumps(rows,indent=2))
