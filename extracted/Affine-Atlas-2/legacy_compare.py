import json,sys,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import LM,encode
from train import seed_all
def main():
    source=Path('original/affine-atlas')
    result={}
    for kind in ['Atlas2','4gram']:
        result[kind]=json.loads(subprocess.check_output([sys.executable,str(source/'natural.py'),kind,'19']))
    tr,te=json.loads((source/'corpus.json').read_text())
    assert not {s[:12] for _,s in tr} & {s[:12] for _,s in te}
    for kind in ('consensus','atlas_edge','atlas','transformer','gru','ssm'):
        seed_all(19,1)
        rng=np.random.default_rng(19)
        model=LM(kind)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        train=torch.tensor([encode(s) for _,s in tr])
        for _ in range(500):
            x=train[rng.integers(len(tr),size=32)]
            logits=model(x[:,:-1])
            loss=F.cross_entropy(logits.flatten(0,1),x[:,1:].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            y=torch.tensor([encode(s) for _,s in te])
            pred=y[:,:12]
            for _ in range(4): pred=torch.cat((pred,model(pred)[:,-1].argmax(-1,keepdim=True)),1)
            match=pred[:,12:]==y[:,12:]
            result[kind]=dict(exact=match.all(1).float().mean().item(),char=match.float().mean().item())
    Path('results/legacy.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
