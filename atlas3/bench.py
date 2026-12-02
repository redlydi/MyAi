import json, statistics, sys, time
from research import ROOT, build
from memory import PackedMemory
import torch
import numpy as np
from torch.nn import functional as F
torch.set_num_threads(1)
torch.manual_seed(19)
kind=sys.argv[1]
m=build(kind)
opt=torch.optim.AdamW(m.parameters(),lr=.002)
mem=PackedMemory.load(ROOT/'memory.npz')
x=torch.randint(258,(12,65))
res={}
for mode in ['train','stream','hybrid']:
    rates=[]
    for repeat in range(4):
        tic=time.perf_counter()
        if mode=='train':
            for i in range(100):
                loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
            tokens=76800
        else:
            with torch.inference_mode():
                state={}
                ids=torch.tensor([[256]])
                tail=[256]
                for i in range(256):
                    z=m(ids,state)[0,0]
                    token=int(mem.distribution(z.numpy(),tail).argmax() if mode=='hybrid' else z.argmax())
                    ids.fill_(token)
                    tail=(tail+[token])[-8:]
                tokens=256
        rates.append(tokens/(time.perf_counter()-tic))
    res[mode]=statistics.median(rates[1:])
(ROOT/'results'/f'bench-{kind}.json').write_text(json.dumps(res,indent=2))
