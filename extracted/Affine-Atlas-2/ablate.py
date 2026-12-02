"""Mechanism controls at equal hidden widths, same data order and optimizer."""
import sys
import torch
from torch.nn import functional as F
import train
from model import LM,EdgeConsensus,Attention

def local_forward(self,x):
    hist=F.pad(x,(0,0,2,0))
    n=x.size(1)
    x=x+self.lags[0]*hist[:,1:n+1]+self.lags[1]*hist[:,:n]
    u,r,q=self.leaves(x)
    return self.mix((q+u*r)/(1+r))

def make(control):
    def build(**args):
        model=LM(**args)
        for block in model.blocks:
            if control=='local':
                block.core.forward=local_forward.__get__(block.core)
            elif control=='flat':
                def leaves(self,x):
                    a,unused,q=self.stats(x).chunk(3,-1)
                    return a.tanh(),torch.ones_like(a),q.tanh()
                block.core.leaves=leaves.__get__(block.core)
                block.core.order.data.zero_()
                block.core.order.requires_grad_(False)
            elif control=='transformer_edges':
                old=block.core
                old.lags=torch.nn.Parameter(torch.stack((torch.full((args['d'],),.5),torch.full((args['d'],),.25))))
                def forward(self,x):
                    hist=F.pad(x,(0,0,2,0))
                    n=x.size(1)
                    return Attention.forward(self,x+self.lags[0]*hist[:,1:n+1]+self.lags[1]*hist[:,:n])
                old.forward=forward.__get__(old)
            else: raise ValueError(control)
        return model
    return build
if __name__=='__main__':
    ctrl=sys.argv.pop(1)
    train.LM=make(ctrl)
    train.main()
