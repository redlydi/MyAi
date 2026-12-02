"""Fresh worlds, split by unique input; labels used only in loss/evaluation."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import LM,encode
from train import seed_all
NAMES=('add','logic','recall','reverse','delay')
def sample(task,n,rng):
    if task=='add':
        a,b=[rng.randrange(10**(n-1),10**n) for _ in range(2)]
        return f'{a}+{b}=',str(a+b).zfill(n+1)
    if task=='logic':
        bits=[rng.randrange(2) for _ in range(n)]
        ops=rng.choices('&|^',k=n-1)
        value=bits[0]
        expr=str(value)
        for op,bit in zip(ops,bits[1:]):
            value={'&':value&bit,'|':value|bit,'^':value^bit}[op]
            expr+=op+str(bit)
        return expr+'=',str(value)
    if task=='recall':
        keys=rng.sample('abcdefghijklmnopqrstuvwx',n)
        vals=rng.choices('01234567',k=n)
        i=rng.randrange(n)
        return ''.join(k+v for k,v in zip(keys,vals))+'?'+keys[i]+'=',vals[i]
    if task=='reverse':
        word=''.join(rng.choices('abcdefgh',k=n))
        return word+'~',word[::-1]
    bit=rng.choice('abcdefgh')
    return bit+''.join(rng.choices('0123456789',k=n))+'?',bit

def bank(task,n,count,rng,seen):
    rows=[]
    while len(rows)<count:
        x,y=sample(task,n,rng)
        if x not in seen:
            seen.add(x)
            rows.append((x,y))
    return rows
def tensors(rows):
    x=torch.tensor([encode(a+b) for a,b in rows])
    return x,len(rows[0][0])
@torch.no_grad()
def score(model,rows):
    correct=total=exact=0
    for i in range(0,len(rows),64):
        x,p=tensors(rows[i:i+64])
        pred=x[:,:p]
        for j in range(p,x.size(1)):
            token=model(pred)[:,-1].argmax(-1,keepdim=True)
            pred=torch.cat((pred,token),1)
        match=pred[:,p:]==x[:,p:]
        correct+=int(match.sum())
        total+=match.numel()
        exact+=int(match.all(1).sum())
    return dict(exact=exact/len(rows),token=correct/total,n=len(rows))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',default='consensus')
    p.add_argument('--train-size',type=int,default=1024)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--seed',type=int,default=19)
    a=p.parse_args()
    seed_all(a.seed,1)
    model=LM(a.kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=random.Random(822)
    train,tests={},{}
    for task,n,long in zip(NAMES,[2,6,6,6,16],[4,12,12,12,64]):
        seen=set()
        train[task]=bank(task,n,1024,rng,seen)[:a.train_size]
        idrows=bank(task,n,256,rng,seen)
        tests[task]={'id':idrows,'long':bank(task,long,256,rng,seen)}
        if task=='delay':
            # Corrupt only irrelevant distractors. Preserve key and question.
            tests[task]['noise']=[(s[0]+''.join('!' if rng.random()<.25 else c for c in s[1:-1])+s[-1],y) for s,y in idrows]
    start=time.perf_counter()
    for i in range(a.steps):
        task=NAMES[i%len(NAMES)]
        x,prefix=tensors(rng.choices(train[task],k=32))
        logits=model(x[:,:-1])[:,prefix-1:]
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),x[:,prefix:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    sec=time.perf_counter()-start
    result={task:{split:score(model,rows) for split,rows in splits.items()} for task,splits in tests.items()}
    path=f'results/tasks-{a.kind}-{a.train_size}.json'
    Path(path).write_text(json.dumps(dict(metrics=result,seconds=sec,args=vars(a)),indent=2))
if __name__=='__main__': main()
