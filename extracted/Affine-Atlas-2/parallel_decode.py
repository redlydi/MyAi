"""Finite Jacobi solver for a block of greedy output bytes."""
import argparse,json,time
from pathlib import Path
import torch
from generate import load,generate
from model import BOS,EOS,encode,decode

@torch.inference_mode()
def solve(model,prompt,size,limit):
    if size<1: raise ValueError('block size must be positive')
    device=next(model.parameters()).device
    prefix=torch.tensor([[BOS,*encode(prompt)]],device=device)
    out=[]
    rounds=[]
    while len(out)<limit:
        width=min(size,limit-len(out))
        guess=torch.full((1,width),32,device=device)
        for it in range(width):
            trial=torch.cat((prefix,guess[:,:-1]),1)
            scores=model(trial)[:,-width:]
            scores[:,:,BOS]=-torch.inf
            new=scores.argmax(-1)
            fixed=torch.equal(new,guess)
            guess=new
            if fixed: break
        rounds.append(it+1)
        values=guess[0].tolist()
        if EOS in values:
            out.extend(values[:values.index(EOS)])
            break
        out.extend(values)
        prefix=torch.cat((prefix,guess),1)
    return decode(out),rounds
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',default='weights/affine-atlas-2-final.pt')
    p.add_argument('--prompt',default='The function ')
    p.add_argument('--size',type=int,default=8)
    p.add_argument('--limit',type=int,default=96)
    p.add_argument('--save')
    a=p.parse_args()
    torch.set_num_threads(1)
    model=load(a.weights,'cpu')
    tic=time.perf_counter()
    sequential=generate(model,a.prompt,a.limit,0,42)
    seqtime=time.perf_counter()-tic
    tic=time.perf_counter()
    text,rounds=solve(model,a.prompt,a.size,a.limit)
    partime=time.perf_counter()-tic
    assert text==sequential
    data=dict(text=text,rounds=rounds,stream_s=seqtime,parallel_s=partime,**vars(a))
    if a.save: Path(a.save).write_text(json.dumps(data,indent=2))
    print(a.prompt+text)
if __name__=='__main__':main()
