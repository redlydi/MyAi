"""NumPy inference for atlas3.npz on desktop and Termux."""
import argparse
import math
from pathlib import Path
import numpy as np

class Mobile:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as source:
            self.w = dict(source)
        self.context = "tables.2.weight" not in self.w
        self.tail = []

    def linear(self, name, x):
        return self.w[name+'.weight'] @ x + self.w[name+'.bias']

    def norm(self, name, x):
        return (x-x.mean()) / np.sqrt(x.var()+1e-5)*self.w[name+'.weight']+self.w[name+'.bias']

    def step(self, token):
        past = self.tail
        self.tail = (past+[int(token)])[-32:]
        x = self.w['embed.weight'][token]
        gates = 1/(1+np.exp(-self.linear('gates', x)))
        values = []
        for i,length in enumerate((2,4) if self.context else (2,4,8,16)):
            table = self.w[f'tables.{i}.weight']
            key = 0
            for b in self.tail[-length:]:
                key = (257*key+b+1) % len(table)
            values.append(table[key]*gates[i])
        if self.context and past:
            x = x + self.w['embed.weight'][past].mean(0)
        x = x+self.linear('read', np.concatenate(values))
        h = self.linear('ff.0', self.norm('norm', x))
        gelu = .5*h*(1+np.array([math.erf(v/math.sqrt(2)) for v in h], dtype=np.float32))
        return self.w['embed.weight'] @ self.norm('out_norm', x+self.linear('ff.2',gelu))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path,default=Path(__file__).with_name('context-9700.npz'))
    p.add_argument('--memory',action='store_true')
    p.add_argument('--prompt',default='The function ')
    p.add_argument('--tokens',type=int,default=128)
    p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--seed',type=int,default=19)
    args=p.parse_args()
    model=Mobile(args.weights)
    if args.memory:
        from memory import PackedMemory
        memory=PackedMemory.load(Path(__file__).with_name('memory.npz'))
    rng=np.random.default_rng(args.seed)
    for b in [256,*args.prompt.encode()]:
        logits=model.step(b)
    output=bytearray()
    for _ in range(args.tokens):
        if args.memory:
            logits=np.log(memory.distribution(logits,model.tail).clip(1e-38))
        logits[256]=-np.inf
        if args.temperature>0:
            probs=np.exp((logits-logits.max())/args.temperature)
            b=int(rng.choice(len(probs),p=probs/probs.sum()))
        else:
            b=int(logits.argmax())
        if b==257: break
        output.append(b)
        logits=model.step(b)
    print(args.prompt+output.decode(errors='replace'))
