"""Optional conditional transduction head. No target alignments are supplied."""
import argparse,json,random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from model import EOS,encode,decode

class Tape(nn.Module):
    def __init__(self,num_modes=3):
        super().__init__()
        self.address=nn.Embedding(num_modes,3)
        nn.init.zeros_(self.address.weight)
    def positions(self,mode,n,j,project=False):
        coeff=self.address(mode)
        if project: coeff=coeff.round().to(torch.int64)
        return coeff[:,0,None]*(n-1)+coeff[:,1,None]*j+coeff[:,2,None]
    def loss(self,mode,x,y,sigma):
        b,n=x.shape
        j=torch.arange(y.size(1),device=x.device)
        addr=self.positions(mode,n,j)
        # Two sentinel cells let endpoint supervision come from ordinary EOS labels.
        i=torch.arange(-1,n+1,device=x.device)
        logw=F.log_softmax(-0.5*((addr[:,:,None]-i)/sigma).square(),-1)
        cells=F.pad(x,(1,1),value=EOS)
        matching=cells[:,None,:]==y[:,:,None]
        return -logw.masked_fill(~matching,-torch.inf).logsumexp(-1).mean()
    @torch.no_grad()
    def read(self,mode,x,limit):
        j=torch.arange(limit,device=x.device)
        a=self.positions(mode,x.size(1),j,True).long()
        val=x.gather(1,a.clamp(0,x.size(1)-1))
        return torch.where((a>=0)&(a<x.size(1)),val,EOS)
def pairs(rng,mode,n,b,seen):
    xs=[]
    while len(xs)<b:
        x=tuple(rng.randrange(97,105) for _ in range(n))
        if (mode,x) not in seen:
            seen.add((mode,x))
            xs.append(x)
    x=torch.tensor(xs)
    # Dataset oracle only. The model never calls this function for inference.
    y=(x.flip([1]),x[:,::2],x)[mode]
    return x,F.pad(y,(0,1),value=EOS)

def experiment():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    rng=random.Random(911)
    m=Tape()
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    seen=set()
    for step in range(1500):
        mode=step%3
        n=rng.choice([6,7,8,9,10,11,12])
        x,y=pairs(rng,mode,n,12,seen)
        sigma=max(.35,2.4*(1-step/1000))
        loss=m.loss(torch.full((len(x),),mode),x,y,sigma)
        opt.zero_grad()
        loss.backward()
        opt.step()
    data={}
    for mode in range(3):
        data[mode]={}
        for n in (8,32,128,4096):
            x,y=pairs(rng,mode,n,128,seen)
            out=m.read(torch.full((len(x),),mode),x,n+3)
            # EOS precedes any extra cells; evaluator compares through true EOS.
            data[mode][n]=float((out[:,:y.size(1)]==y).all(1).float().mean())
    torch.save(m.state_dict(),'weights/tape.pt')
    Path('results/tape.json').write_text(json.dumps(dict(raw=m.address.weight.detach().tolist(),integer=m.address.weight.round().tolist(),scores=data),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--text')
    p.add_argument('--limit',type=int,default=128)
    p.add_argument('--mode',type=int,default=0)
    a=p.parse_args()
    if a.text is None: experiment()
    elif a.text:
        m=Tape()
        m.load_state_dict(torch.load('weights/tape.pt',weights_only=True))
        ids=m.read(torch.tensor([a.mode]),torch.tensor([encode(a.text)]),a.limit)[0].tolist()
        print(decode(ids[:ids.index(EOS)] if EOS in ids else ids))
