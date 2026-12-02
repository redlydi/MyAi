import argparse, hashlib, json, random, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from atlas import Atlas, ContextAtlas
ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / 'extracted/Affine-Atlas-2'
sys.path.insert(0, str(V2))
from model import LM
from train import batch, documents, evaluate

def build(name):
    if name == "context": return ContextAtlas()
    if name == 'short':
        return Atlas((2,4), rank=24)
    if name == 'atlas3':
        return Atlas()
    return LM(name, d=64, layers=2)

def run(name, seed, steps):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    source = V2/'data/manual.json'
    train, val, test = [documents(source, s) for s in ('train','val','test')]
    model = build(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    start = time.perf_counter()
    for _ in range(steps):
        x,y = batch(train,rng,12,64)
        loss = F.cross_entropy(model(x).flatten(0,1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
    elapsed = time.perf_counter()-start
    model.eval()
    with torch.inference_mode():
        ids = train[0][:64][None]
        state = {}
        stream = torch.cat([model(i,state) for i in ids.split(1,1)],1)
        error = float((stream-model(ids)).abs().max())
        assert error < .001
        times = []
        for _ in range(4):
            state = {}
            token = ids[:,:1]
            start = time.perf_counter()
            for _ in range(256):
                token = model(token,state).argmax(-1)
            times.append(time.perf_counter()-start)
    result = dict(name=name, seed=seed, steps=steps, params=sum(p.numel() for p in model.parameters()),
                  train_s=elapsed, greedy_bytes_s=256/np.median(times[1:]), stream_error=error,
                  val=evaluate(model,val,64,'cpu'), test=evaluate(model,test,64,'cpu'),
                  rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  torch=str(torch.__version__), corpus=hashlib.sha256(source.read_bytes()).hexdigest())
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/f'{name}-{seed}-{steps}.json').write_text(json.dumps(result,indent=2))
    if name=='context' and seed==19:
        np.savez_compressed(ROOT/f'context-{steps}.npz', **{k:v.numpy() for k,v in model.state_dict().items()})
    if name=='atlas3' and seed==19:
        torch.save(model.state_dict(),ROOT/'atlas3.pt')
        np.savez_compressed(ROOT/'atlas3.npz', **{k:v.numpy() for k,v in model.state_dict().items()})
    print(name, seed, result['test']['ce'], flush=True)

if __name__ == '__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name',choices=['atlas3','short','context','transformer','consensus'])
    a.add_argument('seed',type=int)
    a.add_argument('--steps',type=int,default=700)
    args=a.parse_args()
    run(args.name,args.seed,args.steps)
