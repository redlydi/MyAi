"""One-thread inference, exact persistent tensor storage, measured CPU work."""
import json,statistics,time
from pathlib import Path
import torch
from model import LM
from train import seed_all

def storage(obj):
    if isinstance(obj,torch.Tensor):
        s=obj.untyped_storage()
        return {s.data_ptr():s.nbytes()}
    items=obj.values() if isinstance(obj,dict) else obj if isinstance(obj,(list,tuple)) else []
    result={}
    for item in items: result.update(storage(item))
    return result

@torch.inference_mode()
def measure(kind):
    seed_all(44,1)
    model=LM(kind).eval()
    ids=torch.randint(256,(1,4096))
    report={}
    for n in (32,256,1024,4096):
        x=ids[:,:n]
        state={}
        # Check all logits for ragged boundaries on a short sequence.
        stream=torch.cat([model(x[:,i:i+1],state) for i in range(min(n,73))],1)
        diff=(stream-model(x[:,:stream.size(1)])).abs().max().item()
        assert diff<1e-4,(kind,diff)
        state={}
        for i in range(n): model(x[:,i:i+1],state)
        cache=sum(storage(state).values())
        # Append an equal-size suffix for each measurement; includes growth at n.
        times=[]
        for i in range(96):
            tic=time.perf_counter_ns()
            model(ids[:,i:i+1],state)
            times.append((time.perf_counter_ns()-tic)/1e9)
        pref=[]
        for _ in range(6):
            tic=time.perf_counter()
            model(x)
            pref.append(time.perf_counter()-tic)
        report[n]=dict(cache_bytes=cache,decode_tok_s=len(times)/sum(times),prefill_s=statistics.median(pref[1:]),parity_max=diff)
    return report
def main():
    results={k:measure(k) for k in ('consensus','atlas_edge','atlas','transformer','gru','ssm')}
    Path('results/systems.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
