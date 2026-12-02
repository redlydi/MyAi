"""Experimental non-monotone variant. Estimate each parity's violation frequency by FWHT."""
import json
from time import perf_counter
import numpy as np
from atlas import Atlas,insert
from tasks import data


class Tolerant(Atlas):
    def fit_counts(self,pairs,tau):
        dim=11+2*self.width
        if dim>18: raise ValueError('exhaustive dual search limited to d<=18')
        counts={}
        for x,y in pairs:
            for a,b,u,v in zip((16,)+x,x+(16,),(0,)+y,y+(0,)):
                row=1|(a<<1)|(b<<6)|(u<<11)|(v<<(11+self.width))
                for key in self.gates(a,b):
                    if key not in counts: counts[key]=np.zeros(1<<dim,dtype=np.int64)
                    counts[key][row]+=1
        for key,z in counts.items():
            n=int(z.sum())
            for i in range(dim):
                block=z.reshape(-1,2,1<<i)
                l,r=block[:,0].copy(),block[:,1].copy()
                block[:,0]=l+r
                block[:,1]=l-r
            good=np.flatnonzero(n-z<=2*n*tau)
            basis={}
            for h in good: insert(basis,int(h))
            self.checks[key]=tuple(basis.values())


if __name__=='__main__':
    rows=[]
    for seed in [811,907,1013,2099,2111,2221]:
        tr,_,te=data('add',seed)
        for rate in [0,.001,.01,.05]:
            rng=np.random.default_rng(seed)
            dirty=[(x,tuple(v^int(rng.random()<rate) for v in y)) for x,y in tr]
            for tau in [0,.1]:
                model=Tolerant(1)
                start=perf_counter()
                model.fit_counts(dirty,tau)
                fit=perf_counter()-start
                ans=[model.predict(x) for x,_ in te]
                rows.append(dict(seed=seed,rate=rate,tau=tau,fit_s=fit,exact=sum(a==y for a,(_,y) in zip(ans,te))/len(te),infeasible=sum(a is None for a in ans)))
    print(json.dumps(rows,indent=2))
