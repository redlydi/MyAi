"""Generate exact target configs without materializing giant tensors."""
from pathlib import Path
import json
import torch
from model import LM,VOCAB
def count(d,f,L):
    return (VOCAB+2)*d+L*(4*d*d+2*d*f+13*d+f)
def main():
    out={}
    Path('configs').mkdir(exist_ok=True)
    for name,p,L in [('100k',10**5,2),('1m',10**6,4),('10m',10**7,8),('100m',10**8,12),('1b',10**9,24),('7b',7*10**9,32),('13b',13*10**9,40)]:
        candidates=[]
        for d in range(16,8193,8):
            f=max(8,round(((p-(VOCAB+2)*d)/L-4*d*d-13*d)/(2*d+1)/8)*8)
            if 1.6*d<=f<=2.4*d: candidates.append((abs(count(d,f,L)-p),abs(f/d-2),d,f))
        _,_,d,f=min(candidates)
        cfg=dict(kind='consensus',d=d,ff=f,layers=L)
        with torch.device('meta'):
            n=sum(q.numel() for q in LM(**cfg).parameters())
        assert n==count(d,f,L)
        Path(f'configs/{name}.json').write_text(json.dumps(cfg,indent=2))
        dense=VOCAB*d+L*(4*d*d+2*d*f)
        out[name]=dict(**cfg,params=n,weights_gb=n*2/1e9,adam_gb=n*16/1e9,
                       example_tokens=20*n,approx_flop=6*dense*20*n,
                       stream_mib=2*(3*13+2)*d*L/2**20)
    Path('results/scales.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
