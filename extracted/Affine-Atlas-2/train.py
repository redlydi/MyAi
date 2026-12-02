import argparse,json,math,random,time,resource,os,tempfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import LM,BOS,EOS,encode,decode

def seed_all(seed,threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
def documents(path,split):
    if Path(path).is_dir():
        from disk_data import DiskDocs
        return DiskDocs(path,split)
    return [torch.tensor([BOS,*encode(s),EOS]) for _,s in json.loads(Path(path).read_text())[split]]
def batch(docs,rng,b,t):
    if hasattr(docs,"batch"): return docs.batch(rng,b,t)
    choices=[i for i,d in enumerate(docs) if len(d)>t]
    if not choices: raise ValueError('documents are shorter than the window')
    weights=np.array([len(docs[i])-t for i in choices],dtype=float)
    ids=rng.choice(choices,b,p=weights/weights.sum())
    chunks=[]
    for i in ids:
        start=int(rng.integers(len(docs[i])-t))
        chunks.append(docs[i][start:start+t+1])
    seq=torch.stack(chunks)
    return seq[:,:-1],seq[:,1:]
@torch.no_grad()
def evaluate(model,docs,t,device):
    model.eval()
    total=n=ok=0
    chunks=docs.eval_chunks(t) if hasattr(docs,"eval_chunks") else (doc[i:i+t+1] for doc in docs for i in range(0,len(doc)-1,t))
    for chunk in chunks:
        s=chunk.to(device)
        z=model(s[None,:-1])[0]
        total+=F.cross_entropy(z,s[1:],reduction='sum').item()
        ok+=(z.argmax(-1)==s[1:]).sum().item()
        n+=z.size(0)
    return dict(ce=total/n,ppl=math.exp(total/n),acc=ok/n,n=n)

def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()

def main():
    p=argparse.ArgumentParser()
    for k,v in dict(kind='consensus',device='cpu',data='data/manual.json',out='weights/run.pt',resume='',metrics='results/train.json',config='').items(): p.add_argument('--'+k,default=v)
    for k,v in dict(steps=500,batch=12,context=64,d=64,layers=2,seed=19,threads=1).items(): p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--cpu-seconds',type=float,default=0,help='optional CPU process-time cap; checked after each complete update')
    a=p.parse_args()
    if a.cpu_seconds and a.device!='cpu': p.error('--cpu-seconds requires CPU')
    seed_all(a.seed,a.threads)
    rng=np.random.default_rng(a.seed)
    ck=torch.load(a.resume,map_location='cpu',weights_only=True) if a.resume else None
    cfg=ck['config'] if ck else (json.loads(Path(a.config).read_text()) if a.config else dict(kind=a.kind,d=a.d,layers=a.layers))
    model=LM(**cfg).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    start=0
    if ck:
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        rng.bit_generator.state=ck['rng']
        start=ck['step']
    docs=documents(a.data,'train')
    val,test=[documents(a.data,s) for s in ('val','test')]
    initial=evaluate(model,val,a.context,a.device)
    log=[]
    if a.device.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    sync(a.device)
    tic=time.perf_counter()
    cpu_start=time.process_time()
    if a.steps<1: raise ValueError("steps must be positive")
    for step in range(start,start+a.steps):
        model.train()
        x,y=batch(docs,rng,a.batch,a.context)
        z=model(x.to(a.device))
        loss=F.cross_entropy(z.flatten(0,1),y.to(a.device).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step-start)%100==0: log.append([step+1,float(loss.detach())])
        if a.cpu_seconds and time.process_time()-cpu_start>=a.cpu_seconds: break
    done=step-start+1
    cpu_seconds=time.process_time()-cpu_start
    sync(a.device)
    sec=time.perf_counter()-tic
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=Path(a.out).parent,delete=False) as tmp:
        temporary=tmp.name
    try:
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),config=cfg,step=start+done,rng=rng.bit_generator.state),temporary)
        os.replace(temporary,a.out)
    finally:
        Path(temporary).unlink(missing_ok=True)
    result=dict(config=cfg,seed=a.seed,steps=done,cpu_seconds=cpu_seconds,initial_val=initial,val=evaluate(model,val,a.context,a.device),test=evaluate(model,test,a.context,a.device),params=sum(p.numel() for p in model.parameters()),seconds=sec,tokens_s=done*a.batch*a.context/sec,history=log,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,peak_vram_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,torch=str(torch.__version__),args=vars(a))
    Path(a.metrics).parent.mkdir(parents=True,exist_ok=True)
    Path(a.metrics).write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
