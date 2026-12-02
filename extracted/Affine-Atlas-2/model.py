"""Dyadic precision consensus and causal reference models."""
import math
import torch
from torch import nn
from torch.nn import functional as F

BOS, EOS, VOCAB = 256, 257, 258

def encode(text):
    return list(text.encode('utf-8'))

def decode(ids):
    return bytes(i for i in ids if i < 256).decode('utf-8', errors='replace')

class Consensus(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.stats = nn.Linear(d, 3*d)
        self.order = nn.Parameter(torch.zeros(d))
        self.mix = nn.Linear(d, d)

    def leaves(self, x):
        a, b, q = self.stats(x).chunk(3, -1)
        return a.tanh(), 1+b.sigmoid(), q.tanh()

    def finish(self,q,u,r,num,den):
        return self.mix(num/den)

    def forward(self, x):
        u, r, q = self.leaves(x)
        num, den = q, torch.ones_like(q)
        s, w = u*r, r
        detail = torch.zeros_like(s)
        t = torch.arange(1, x.size(1)+1, device=x.device)
        size = 1
        order = self.order.tanh()
        while s.size(1):
            index = t//size-1
            valid = (index>=0)[None,:,None]
            idx = index.clamp_min(0)
            num = num + valid*(s+order*detail).index_select(1,idx)
            den = den + valid*w.index_select(1,idx)
            pairs = s.size(1)//2
            left, right = s[:,:2*pairs:2], s[:,1:2*pairs:2]
            detail = (right-left)*0.5
            s = (left+right)*0.5
            w = (w[:,:2*pairs:2]+w[:,1:2*pairs:2])*0.5
            size *= 2
        return self.finish(q,u,r,num,den)

    def step(self, x, state):
        u,r,q = self.leaves(x)
        num = q
        s, w = u*r, r
        detail = torch.zeros_like(s)
        count = state.get('count',0)+1
        state['count'] = count
        levels = state.setdefault('levels',[])
        scale = 1
        k = 0
        while True:
            prev = levels[k] if k < len(levels) else None
            node = (s,w,s+self.order.tanh()*detail)
            if prev is None:
                levels.append(node)
            else:
                levels[k] = node
            if count % (2*scale):
                break
            left, left_r, _ = prev
            detail = (s-left)*0.5
            s,w = (s+left)*0.5,(w+left_r)*0.5
            scale *= 2
            k += 1
        den = torch.ones_like(num)
        for _,w,v in levels:
            num,den = num+v,den+w
        return self.finish(q,u,r,num,den)

class EdgeConsensus(Consensus):
    """Two learned diagonal lags on each leaf before estimating its equation."""
    def __init__(self,d):
        super().__init__(d)
        self.lags = nn.Parameter(torch.stack((torch.full((d,),.5),torch.full((d,),.25))))

    def forward(self,x):
        history = F.pad(x,(0,0,2,0))
        length = x.size(1)
        leaf = x+self.lags[0]*history[:,1:1+length]+self.lags[1]*history[:,:length]
        return super().forward(leaf)

    def step(self,x,state):
        prev = state.get('previous',0)
        leaf = x+self.lags[0]*prev+self.lags[1]*state.get('older',0)
        state['previous'],state['older'] = x,prev
        return super().step(leaf,state)

class AdaptiveConsensus(EdgeConsensus):
    def __init__(self,d):
        super().__init__(d)
        self.global_logit = nn.Parameter(torch.full((d,),-2.0))

    def finish(self,q,u,r,num,den):
        local = (q+u*r)/(1+r)
        z = torch.lerp(local,num/den,self.global_logit.sigmoid())
        return self.mix(z)

class Attention(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.qkv = nn.Linear(d,3*d)
        self.mix = nn.Linear(d,d)
        self.heads = 4

    def parts(self,x):
        b,t,d = x.shape
        return [v.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
                for v in self.qkv(x).chunk(3,-1)]

    def forward(self,x):
        q,k,v = self.parts(x)
        out = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.mix(out.transpose(1,2).reshape_as(x))

    def step(self,x,state):
        q,k,v = self.parts(x)
        n = state.get('length',0)
        if 'k' not in state or state['k'].size(2)==n:
            shape = (k.size(0),k.size(1),max(1,2*n),k.size(3))
            for key,source in (('k',k),('v',v)):
                cache = source.new_empty(shape)
                if n: cache[:,:,:n].copy_(state[key])
                state[key] = cache
        state['k'][:,:,n:n+1].copy_(k)
        state['v'][:,:,n:n+1].copy_(v)
        state['length'] = n+1
        out = F.scaled_dot_product_attention(q,state['k'][:,:,:n+1],state['v'][:,:,:n+1])
        return self.mix(out.transpose(1,2).reshape_as(x))

class Diagonal(nn.Module):
    """Fixed diagonal SSM, parallel tree evaluation of the recurrence."""
    def __init__(self,d):
        super().__init__()
        self.logit = nn.Parameter(torch.linspace(-1,5,d))
        self.inp, self.out = nn.Linear(d,d),nn.Linear(d,d)
    def forward(self,x):
        a = self.logit.sigmoid()
        z = (1-a)*self.inp(x)
        stride = 1
        while stride < x.size(1):
            z = torch.cat((z[:,:stride],z[:,stride:]+a*z[:,:-stride]),1)
            a,stride = a*a,stride*2
        return self.out(z)
    def step(self,x,state):
        a = self.logit.sigmoid()
        h = (1-a)*self.inp(x)+a*state.get('h',0)
        state['h'] = h
        return self.out(h)

class Gated(nn.GRU):
    def __init__(self,d):
        super().__init__(d,d,batch_first=True)
    def forward(self,x):
        return super().forward(x)[0]
    def step(self,x,state):
        y,state['h'] = super().forward(x,state.get('h'))
        return y

class Block(nn.Module):
    def __init__(self,kind,d,ff):
        super().__init__()
        self.norm, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.core = dict(consensus=AdaptiveConsensus,atlas=Consensus,atlas_edge=EdgeConsensus,transformer=Attention,ssm=Diagonal,gru=Gated)[kind](d)
        self.ff = nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))

    def forward(self,x,state=None):
        h = self.norm(x)
        x = x+(self.core(h) if state is None else self.core.step(h,state))
        return x+self.ff(self.norm2(x))

class LM(nn.Module):
    def __init__(self,kind='consensus',d=64,layers=2,ff=None):
        super().__init__()
        self.kind = kind
        ff = ff or {'consensus':2*d,'atlas':2*d,'atlas_edge':2*d,'transformer':2*d,'gru':d,'ssm':3*d}[kind]
        self.embed = nn.Embedding(VOCAB,d)
        nn.init.normal_(self.embed.weight,std=0.1)
        self.blocks = nn.ModuleList(Block(kind,d,ff) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
    def forward(self,ids,state=None):
        x = self.embed(ids)
        if self.kind=='transformer':
            offset = 0 if state is None else state.get('count',0)
            t = torch.arange(offset,offset+ids.size(1),device=x.device)
            freq = torch.exp(torch.arange(0,x.size(-1),2,device=x.device)*(-math.log(10000)/x.size(-1)))
            phase = t[:,None]*freq
            x = x+0.1*torch.stack((phase.sin(),phase.cos()),-1).flatten(-2)
        if state is not None:
            if ids.size(1)!=1: raise ValueError('stream input must contain one token')
            state['count'] = state.get('count',0)+1
        for i,block in enumerate(self.blocks):
            x = block(x,None if state is None else state.setdefault(i,{}))
        return F.linear(self.norm(x),self.embed.weight)
