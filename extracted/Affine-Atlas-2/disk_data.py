"""Pack split-tagged JSONL incrementally; random windows have bounded byte I/O."""
import argparse,json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from model import BOS,EOS

def pack(source,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with ExitStack() as stack:
        dst={s:(stack.enter_context((out/(s+'.bin')).open('wb')),
                stack.enter_context((out/(s+'.len')).open('wb'))) for s in ('train','val','test')}
        with open(source,encoding='utf-8') as f:
            for line in f:
                item=json.loads(line)
                data=np.frombuffer(item['text'].encode(),dtype=np.uint8).astype('<u2')
                body,lens=dst[item['split']]
                np.array([BOS],dtype='<u2').tofile(body)
                data.tofile(body)
                np.array([EOS],dtype='<u2').tofile(body)
                np.array([len(data)+2],dtype='<i8').tofile(lens)

class DiskDocs:
    def __init__(self,path,split):
        root=Path(path)
        self.tokens=np.memmap(root/(split+'.bin'),dtype='<u2',mode='r')
        self.lengths=np.fromfile(root/(split+'.len'),dtype='<i8')
        self.ends=self.lengths.cumsum()
        if not len(self.ends) or self.ends[-1]!=len(self.tokens):
            raise ValueError(f'incomplete split {split}')
        self.index={}
    def slice(self,i,lo,hi):
        start=self.ends[i]-self.lengths[i]
        return torch.from_numpy(self.tokens[start+lo:start+hi].astype('int64'))
    def eval_chunks(self,t):
        for i,n in enumerate(self.lengths):
            for j in range(0,n-1,t):
                yield self.slice(i,j,min(n,j+t+1))
    def batch(self,rng,b,t):
        if t not in self.index:
            self.index[t]=np.maximum(self.lengths-t,0).cumsum()
        ends=self.index[t]
        if ends[-1]<=0: raise ValueError('no eligible windows')
        ids=rng.integers(ends[-1],size=b)
        docs=ends.searchsorted(ids,side='right')
        starts=ids-np.where(docs>0,ends[docs-1],0)
        seq=torch.stack([self.slice(i,j,j+t+1) for i,j in zip(docs,starts)])
        return seq[:,:-1],seq[:,1:]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jsonl')
    p.add_argument('output')
    a=p.parse_args()
    pack(a.jsonl,a.output)
