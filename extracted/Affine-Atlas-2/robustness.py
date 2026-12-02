import json,math
from pathlib import Path
import torch
from torch.nn import functional as F
from generate import load,generate
from train import documents
def main():
    torch.set_num_threads(1)
    data={}
    with torch.inference_mode():
        for k in ('consensus','atlas_edge','atlas','transformer','ssm','gru'):
            m=load('weights/'+k+'.pt','cpu')
            rng=torch.Generator().manual_seed(920)
            loss=n=sub=0
            for doc in documents('data/manual.json','test'):
                for j in range(0,len(doc)-1,64):
                    chunk=doc[j:j+65]
                    x,y=chunk[:-1].clone(),chunk[1:]
                    mask=(torch.rand(len(x),generator=rng)<.1)&(x<256)
                    x[mask]=torch.randint(32,127,(int(mask.sum()),),generator=rng)
                    sub+=int(mask.sum())
                    loss+=F.cross_entropy(m(x[None])[0],y,reduction='sum').item()
                    n+=len(y)
            data[k]=dict(ce=loss/n,ppl=math.exp(loss/n),positions=sub,n=n)
    m=load('weights/affine-atlas-2-final.pt','cpu')
    data['samples']=[dict(prompt=p,continuation=generate(m,p,160,.75,42)) for p in ['The function ','If the value ','A class ']]
    Path('results/robustness.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
