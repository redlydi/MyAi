"""Fixed training-only associative memory with Witten–Bell interpolation."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

class Memory:
    def __init__(self, corpus, order=8):
        self.order = order
        self.counts = {}
        rows = json.loads(Path(corpus).read_text())['train']
        for _, text in rows:
            seq = [256,*text.encode(),257]
            for end in range(1,len(seq)):
                for n in range(1,min(order,end)+1):
                    key = tuple(seq[end-n:end])
                    if key not in self.counts:
                        self.counts[key] = Counter()
                    self.counts[key][seq[end]] += 1
        # Drop singleton contexts. The neural prior carries unseen events.
        self.counts = {k:(c,sum(c.values()),len(c)) for k,c in self.counts.items()
                       if sum(c.values()) >= 2}

    def components(self, tail):
        for n in range(1,min(len(tail),self.order)+1):
            row = self.counts.get(tuple(tail[-n:]))
            if row is not None:
                yield row

    def distribution(self, logits, tail):
        p=np.exp(logits-logits.max())
        p=p/p.sum()
        for counts,total,kinds in self.components(tail):
            reserve=4*kinds
            p *= reserve
            for token,count in counts.items():
                p[token]+=count
            p /= total+reserve
        return p

class PackedMemory:
    """Read-only suffix trie with sparse next-byte histograms."""
    def __init__(self, weights):
        self.edges, self.offsets, self.tokens, self.freq, self.totals = weights

    @classmethod
    def compile(cls, source):
        keys=sorted(source.counts,key=lambda k:(len(k),k[::-1]))
        ids={():0}
        edges=[]
        tokens=[]
        freq=[]
        offsets=[0,0]
        totals=[0]
        for idx,key in enumerate(keys,1):
            ids[key]=idx
            edges.append(ids[key[1:]]*258+key[0])
            counts,total,_=source.counts[key]
            for token,n in sorted(counts.items()):
                tokens.append(token)
                freq.append(n)
            totals.append(total)
            offsets.append(len(tokens))
        assert all(a<b for a,b in zip(edges,edges[1:]))
        return cls([np.asarray(v,dtype=d) for v,d in zip((edges,offsets,tokens,freq,totals),
                    ('int32','int32','uint16','uint32','uint32'))])

    def distribution(self, logits, tail):
        p=np.exp(logits-logits.max())
        p/=p.sum()
        node=0
        for token in reversed(tail[-8:]):
            key=node*258+token
            i=self.edges.searchsorted(np.int32(key))
            if i==len(self.edges) or self.edges[i]!=key: break
            node=i+1
            lo,hi=self.offsets[node:node+2]
            reserve=4*(hi-lo)
            p*=reserve
            p[self.tokens[lo:hi]]+=self.freq[lo:hi]
            p/=reserve+self.totals[node]
        return p

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as w:
            return cls([w[k] for k in ('edges','offsets','tokens','freq','totals')])

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    m=Memory(root.parent/'extracted/Affine-Atlas-2/data/manual.json')
    p=PackedMemory.compile(m)
    rng=np.random.default_rng(19)
    for i in range(100):
        tail=list(m.counts)[i*101]
        logits=rng.standard_normal(258)
        np.testing.assert_allclose(m.distribution(logits,tail),p.distribution(logits,tail))
    np.savez_compressed(root/'memory.npz',**vars(p))
