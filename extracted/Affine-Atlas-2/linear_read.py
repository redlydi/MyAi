"""Equivalent event-scan variant; optional, double accumulation for testing."""
import json,time,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
from model import Consensus
def event_read(layer,x):
    u,r,q=layer.leaves(x)
    s,w=u*r,r
    detail=torch.zeros_like(s)
    size=1
    diffs,ends=[],[]
    order=layer.order.tanh()
    while s.size(1):
        stat=torch.cat((s+order*detail,w),-1)
        diffs.append(torch.diff(stat,dim=1,prepend=torch.zeros_like(stat[:,:1])))
        ends.append(torch.arange(size-1,x.size(1),size,device=x.device))
        n=s.size(1)//2
        l,rgt=s[:,:2*n:2],s[:,1:2*n:2]
        detail=(rgt-l)*.5
        s=(l+rgt)*.5
        w=(w[:,:2*n:2]+w[:,1:2*n:2])*.5
        size*=2
    buf=x.new_zeros((*x.shape[:2],2*x.size(-1)),dtype=torch.float64)
    totals=buf.index_add(1,torch.cat(ends),torch.cat(diffs,1).double()).cumsum(1)
    num,den=totals.to(x.dtype).chunk(2,-1)
    return layer.mix((q+num)/(1+den))
def main():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    layer=Consensus(64).double()
    x=torch.randn(2,73,64,dtype=torch.double,requires_grad=True)
    y=layer(x)
    z=event_read(layer,x)
    v=torch.randn_like(y)
    def grads(out):return torch.autograd.grad((out*v).sum(),[x,*layer.parameters()])
    delta=max(float((a-b).abs().max()) for a,b in zip(grads(y),grads(z)))
    report=dict(forward_delta=(y-z).abs().max().item(),gradient_delta=delta)
    assert report['forward_delta']<1e-10 and delta<1e-10
    layer=layer.float()
    with torch.inference_mode():
        for n in [64,512,4096,16384]:
            x=torch.randn(1,n,64)
            item={}
            for name,fn in [('direct',layer),('events',lambda x:event_read(layer,x))]:
                ts=[]
                for _ in range(6):
                    tic=time.perf_counter()
                    fn(x)
                    ts.append(time.perf_counter()-tic)
                item[name]=statistics.median(ts[1:])
            report[n]=item
    Path('results/linear.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
