"""Export or verify compact learned bases independently of regenerating training labels."""
import json,sys
from pathlib import Path
from atlas import Atlas
from tasks import WIDTH,data
from certify import verify
from coupled import World,Variant,certify

FILE=Path(__file__).with_name('checkpoints.json')
TASKS=['add','compose','logic','parity','suffix']
WORLDS=[1427,1663,1877]

def encode(m):
    return [[list(key),sorted(basis.values())] for key,basis in m.bases.items()]

def restore(model,rows):
    for key,basis in rows:
        key=tuple(tuple(part) if isinstance(part,list) else part for part in key)
        model.bases[key]={r.bit_length()-1:r for r in basis}
    return model

def build():
    import numpy as np
    out=[]
    for seed in [19,53,97,811]:
        for task in TASKS:
            m=Atlas(WIDTH[task])
            m.update(data(task,seed)[0])
            out.append(dict(task=task,seed=seed,bases=encode(m)))
    for seed in WORLDS:
        world=World(seed)
        rng=np.random.default_rng(seed+391)
        examples={}
        while len(examples)<96:
            x=tuple(map(int,rng.integers(4,size=12)))
            examples[x]=world.label(x)
        for kind in ['Atlas2','Pair']:
            m=Variant(kind)
            m.update(examples.items())
            out.append(dict(task='hidden',kind=kind,seed=seed,bases=encode(m)))
    FILE.write_text(json.dumps(out,separators=(',',':')))

def check():
    count=0
    for row in json.loads(FILE.read_text()):
        task=row['task']
        if task=='hidden':
            m=restore(Variant(row['kind']),row['bases'])
            assert certify(m,World(row['seed']))==(24,24)
        else:
            m=restore(Atlas(WIDTH[task]),row['bases'])
            assert verify(m,task)['ok']
        count+=1
    print(count,'frozen models verified')
if __name__=='__main__':
    if '--build' in sys.argv: build()
    check()
