"""Deterministic synthetic tasks. Inputs/outputs are aligned integer symbols."""
import numpy as np
TASKS = ['memory','parity','compose','logic','add','suffix','text','reverse']
WIDTH = dict(memory=1,parity=1,compose=2,logic=1,add=1,suffix=1,text=4,reverse=1)
WORDS = ['the','robot','robots','pilot','pilots','sees','see','greets','greet','bird','birds','cat','cats','.']


def draw(task, length, rng, split):
    order = range(length)
    alphabet = {'memory':4,'parity':2,'compose':4,'logic':3,'add':4,'suffix':2,'reverse':2}.get(task, 2)
    x = tuple(map(int,rng.integers(alphabet,size=length)))
    y = []
    state = 0
    if task == 'memory':
        y = rng.integers(2,size=length)
    elif task == 'text':
        x = []
        for _ in range(length // 6):
            sub, verb, obj = map(int,(rng.integers(4),rng.integers(2),rng.integers(4)))
            x.extend([0,1+sub,5+verb,0,7+obj,11])
            y.extend([0,1+sub,5+2*verb+(sub%2),0,9+obj,13])
    elif task == 'reverse':
        y = x[::-1]
    elif task == 'add':
        for s in x:
            t = (s & 1) + (s >> 1) + state
            y.append(t & 1)
            state = t >> 1
    elif task == 'logic':
        # Reachability on a directed path: 0=blocked, 1=pass, 2=local fact.
        for s in x:
            state = int(s == 2 or (s == 1 and state))
            y.append(state)
    elif task == 'compose':
        # Four affine actions on a 2-bit register; report every intermediate state.
        for s in x:
            if s == 0: state ^= 1
            if s == 1: state = (state >> 1) | ((state & 1) << 1)
            if s == 2: state ^= (state & 1) << 1
            if s == 3: state ^= 2
            y.append(state)
    else:
        for i in (reversed(order) if task == 'suffix' else order):
            state ^= x[i]
            y.append(state)
        if task == 'suffix': y.reverse()
    return tuple(x),tuple(map(int,y))


def data(task,seed,n=96,test=80):
    rng = np.random.default_rng(seed)
    used = set()
    def unique(k,length,split):
        result = []
        while len(result)<k:
            x,y = draw(task,length,rng,split)
            if x not in used:
                used.add(x)
                result.append((x,y))
        return result
    train = unique(n,12,'train')
    return train, (train[:test] if task=='memory' else unique(test,12,'id')), unique(test,24,'long')
