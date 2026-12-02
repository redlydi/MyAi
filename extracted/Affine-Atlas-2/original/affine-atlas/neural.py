"""Small fully trainable NumPy baselines; one self-attention block or bidirectional GRU."""
import numpy as np


def norm(x):
    delta = x - x.mean(-1, keepdims=True)
    inv = 1 / np.sqrt((delta * delta).mean(-1, keepdims=True) + 1e-5)
    return delta * inv, inv


def norm_grad(g, v, inv):
    return inv * (g - g.mean(-1, keepdims=True) - v * (v*g).mean(-1,keepdims=True))


def mmgrad(a,b):
    return a.reshape(-1,a.shape[-1]).T @ b.reshape(-1,b.shape[-1])


class Net:
    def __init__(self, kind, width, seed, d=16, bitwise=False):
        self.kind, self.d = kind, d
        self.bitwise, self.width = bitwise, width
        output = width if bitwise else 2**width
        self.rng = np.random.default_rng(seed)
        self.p = {}
        def weight(k,a,b):
            self.p[k] = (self.rng.standard_normal((a,b))/np.sqrt(a)).astype('f')
        def bias(k,b):
            self.p[k] = np.zeros(b,dtype='f')
        weight('emb',16,d)
        if kind == 'Transformer':
            for k in ['q','k','v','o']: weight(k,d,d)
            weight('f',d,2*d)
            weight('g',2*d,d)
            bias('bf',2*d)
            bias('bg',d)
            for i in [1,2]:
                self.p['scale'+str(i)] = np.ones(d,dtype='f')
                bias('bias'+str(i),d)
            weight('head',d,output)
        else:
            for k in ['L','R']:
                for name in ['x','h']:
                    weight(k+name,d,3*d)
                bias(k+'b',3*d)
            weight('head',2*d,output)
        bias('out',output)
        self.m = {k:np.zeros_like(v) for k,v in self.p.items()}
        self.v = {k:np.zeros_like(v) for k,v in self.p.items()}
        self.step = 0

    def recurrent(self,x,k):
        p,d=self.p,self.d
        zinput = x @ p[k+'x'] + p[k+'b']
        h = np.zeros((len(x),d),dtype='f')
        outputs,cache=[],[]
        for zt in zinput.transpose(1,0,2):
            hlin = h @ p[k+'h']
            z,r = np.split(1/(1+np.exp(-(zt[:,:2*d]+hlin[:,:2*d]))),2,axis=-1)
            n = np.tanh(zt[:,2*d:]+r*hlin[:,2*d:])
            cache.append((h,z,r,n,hlin[:,2*d:]))
            h = z*h + (1-z)*n
            outputs.append(h)
        return np.stack(outputs,axis=1),cache

    def recurrence_grad(self,x,k,cache,go,gr):
        p,d=self.p,self.d
        dh = np.zeros_like(go[:,0])
        gx = np.empty((*x.shape[:2],3*d),dtype='f')
        gh = np.empty_like(gx)
        for t in reversed(range(x.shape[1])):
            h,z,r,n,hn = cache[t]
            out = go[:,t]+dh
            gn = out*(1-z)*(1-n*n)
            gz = out*(h-n)*z*(1-z)
            kr = gn*hn*r*(1-r)
            gx[:,t] = np.concatenate((gz,kr,gn),-1)
            gh[:,t] = np.concatenate((gz,kr,gn*r),-1)
            dh = out*z + gh[:,t] @ p[k+'h'].T
        gr[k+'x'] = mmgrad(x,gx)
        gr[k+'h'] = mmgrad(np.stack([v[0] for v in cache],1),gh)
        gr[k+'b'] = gx.sum((0,1))
        return gx @ p[k+'x'].T

    def run(self,ids,labels=None):
        p,d = self.p,self.d
        x = p['emb'][ids]
        if self.kind=='Transformer':
            t = ids.shape[1]
            phase = np.arange(t)[:,None] / (10000**(np.arange(0,d,2)/d))
            pos = np.stack((np.sin(phase),np.cos(phase)),-1).reshape(t,d).astype('f')
            x = x + pos
            def heads(v):
                return v.reshape(len(x),t,2,d//2).transpose(0,2,1,3)
            def join(v):
                return v.transpose(0,2,1,3).reshape(len(x),t,d)
            q,k,v = [heads(x @ p[name]) for name in ['q','k','v']]
            scores = (q @ k.swapaxes(-1,-2)) / np.float32(np.sqrt(d//2))
            att = np.exp(scores-scores.max(-1,keepdims=True))
            att /= att.sum(-1,keepdims=True)
            ctx = join(att @ v)
            n1,i1 = norm(x + ctx @ p['o'])
            u = n1 * p['scale1'] + p['bias1']
            f = np.maximum(0,u @ p['f'] + p['bf'])
            n2,i2 = norm(u + f @ p['g']+p['bg'])
            h = n2*p['scale2']+p['bias2']
        else:
            left,lc = self.recurrent(x,'L')
            right,rc = self.recurrent(x[:,::-1],'R')
            h = np.concatenate((left,right[:,::-1]),-1)
        logits = h @ p['head']+p['out']
        if self.bitwise:
            shifts=np.arange(self.width)
            if labels is None: return ((logits>=0).astype(int) << shifts).sum(-1)
            targets=((labels[:,:,None] >> shifts)&1).astype('f')
            loss=np.mean(np.logaddexp(0,logits)-targets*logits)
            prob=(1/(1+np.exp(-logits))-targets)/targets.size
        else:
            if labels is None: return logits.argmax(-1)
            prob = np.exp(logits-logits.max(-1,keepdims=True))
            prob /= prob.sum(-1,keepdims=True)
            flat=prob.reshape(-1,prob.shape[-1])
            idx = np.arange(labels.size),labels.ravel()
            loss = -np.log(np.maximum(flat[idx],1e-30)).mean()
            flat[idx] -= 1
            prob /= labels.size
        gr = {'head':mmgrad(h,prob),'out':prob.sum((0,1))}
        gh = prob @ p['head'].T
        if self.kind=='Transformer':
            gr['scale2'],gr['bias2']=(gh*n2).sum((0,1)),gh.sum((0,1))
            gu = norm_grad(gh*p['scale2'],n2,i2)
            gr['g'],gr['bg']=mmgrad(f,gu),gu.sum((0,1))
            gf=(gu @ p['g'].T)*(f>0)
            gr['f'],gr['bf']=mmgrad(u,gf),gf.sum((0,1))
            gu=gu+gf @ p['f'].T
            gr['scale1'],gr['bias1']=(gu*n1).sum((0,1)),gu.sum((0,1))
            gx=norm_grad(gu*p['scale1'],n1,i1)
            gr['o']=mmgrad(ctx,gx)
            gc=heads(gx @ p['o'].T)
            ga=gc @ v.swapaxes(-1,-2)
            gs=att*(ga-(ga*att).sum(-1,keepdims=True))/np.float32(np.sqrt(d//2))
            dq,dk,dv=join(gs @ k),join(gs.swapaxes(-1,-2) @ q),join(att.swapaxes(-1,-2) @ gc)
            for name,g in [('q',dq),('k',dk),('v',dv)]:
                gr[name]=mmgrad(x,g)
                gx=gx+g @ p[name].T
        else:
            gx=self.recurrence_grad(x,'L',lc,gh[:,:,:d],gr)
            gx+=self.recurrence_grad(x[:,::-1],'R',rc,gh[:,::-1,d:],gr)[:,::-1]
        gr['emb']=np.zeros_like(p['emb'])
        np.add.at(gr['emb'],ids,gx)
        return float(loss),gr

    def train_step(self,x,y):
        _,gr=self.run(x,y)
        self.step+=1
        for k,g in gr.items():
            m,v=self.m[k],self.v[k]
            m*=0.9
            m+=0.1*g
            v*=0.999
            v+=0.001*g*g
            self.p[k]-=0.008*(m/(1-0.9**self.step))/(np.sqrt(v/(1-0.999**self.step))+1e-8)
