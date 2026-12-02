import json, sys, math, time
import numpy as np
import torch
from memory import Memory
from research import ROOT,V2,documents,build
from generate import load

def main():
    torch.set_num_threads(1)
    corpus=V2/'data/manual.json'
    mem=Memory(corpus)
    net=build('context')
    with np.load(ROOT/'context-9700.npz') as archive:
        net.load_state_dict({k:torch.from_numpy(archive[k]) for k in archive.files})
    models={'context':net,'consensus':load(V2/'weights/affine-atlas-2-final.pt','cpu'),
            'transformer':load(V2/'weights/transformer-final.pt','cpu')}
    result={}
    for name,model in models.items():
        scores={}
        for split in ['val','test']:
            losses=np.zeros(2)
            length=0
            for doc in documents(corpus,split):
                for start in range(0,len(doc)-1,64):
                    chunk=doc[start:start+65]
                    logp=model(chunk[:-1][None])[0].log_softmax(-1)
                    raw=logp.gather(1,chunk[1:,None]).flatten().tolist()
                    seq=chunk.tolist()
                    for t,prior in enumerate(raw):
                        prob=math.exp(prior)
                        for c,n,k in mem.components(seq[max(0,t+1-mem.order):t+1]):
                            prob=(4*k*prob+c[seq[t+1]])/(4*k+n)
                        losses += [-prior,-math.log(prob)]
                    length += len(raw)
            scores[split]=dict(neural=losses[0]/length,hybrid=losses[1]/length,n=length)
        result[name]=scores
    result['memory'] = dict(contexts=len(mem.counts), transitions=sum(len(row[0]) for row in mem.counts.values()))
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    with torch.inference_mode(): main()
