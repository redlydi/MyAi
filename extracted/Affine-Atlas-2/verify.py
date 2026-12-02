"""Regression checks especially at dyadic carries, resume, splits and disk mode."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from model import LM
from disk_data import pack,DiskDocs
from train import documents, evaluate
def main():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    report={}
    with torch.inference_mode():
        for k in ('consensus','atlas_edge','atlas','transformer','ssm','gru'):
            m=LM(k)
            x=torch.randint(256,(2,259))
            s={}
            z=torch.cat([m(x[:,i:i+1],s) for i in range(x.size(1))],1)
            y=m(x)
            err=(z-y).abs().max().item()
            x[:,129:]=0
            causal=(m(x)[:,:129]-y[:,:129]).abs().max().item()
            assert err<1e-4 and causal<1e-5
            report[k]=[err,causal]
    d=json.loads(Path('data/manual.json').read_text())
    spans={}
    for k,docs in d.items():
        spans[k]=set()
        for _,text in docs:
            raw=text.encode()
            spans[k].update(raw[i:i+32] for i in range(len(raw)-31))
    for k,l in [('train','test'),('train','val'),('val','test')]:
        assert spans[k].isdisjoint(spans[l])
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        f=path/'corpus.jsonl'
        f.write_text(''.join(json.dumps(dict(split=k,text=s))+'\n' for k,docs in d.items() for _,s in docs[:1]))
        pack(f,path/'packed')
        dd=DiskDocs(path/'packed','test')
        m=LM()
        direct=evaluate(m,documents('data/manual.json','test')[:1],64,'cpu')
        assert direct==evaluate(m,dd,64,'cpu')
        xx,yy=dd.batch(np.random.default_rng(1),5,64)
        assert xx.shape==(5,64) and torch.equal(xx[:,1:],yy[:,:-1])
        def run(name,steps,resume=None):
            ck=path/(name+'.pt')
            args=[sys.executable,'train.py','--steps',str(steps),'--data',str(path/'packed'),'--out',str(ck),'--metrics',str(path/(name+'.json'))]
            if resume: args+=['--resume',str(resume)]
            subprocess.run(args,check=True)
            return ck
        full=run('full',4)
        after=run('after',2,run('first',2))
        a,b=[torch.load(f,weights_only=True)['model'] for f in (full,after)]
        report['resume_delta']=max((a[k]-b[k]).abs().max().item() for k in a)
        assert report['resume_delta']==0
    Path('results/verification.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
