import itertools, json
from pathlib import Path
import numpy as np
import torch
from research import V2, ROOT, build
from mobile import Mobile

def audit():
    data=json.loads((V2/'data/manual.json').read_text())
    def spans(rows):
        return {b[i:i+32] for _,s in rows for b in [s.encode()] for i in range(len(b)-31)}
    sets={k:spans(v) for k,v in data.items()}
    overlap={a+'-'+b:len(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2)}
    assert not any(overlap.values())
    torch.set_num_threads(1)
    m=build('context')
    with np.load(ROOT/'context-9700.npz') as a:
        m.load_state_dict({k:torch.from_numpy(a[k]) for k in a.files})
    mob=Mobile(ROOT/'context-9700.npz')
    seq=[256,*bytes(range(256))]
    with torch.inference_mode():
        y=m(torch.tensor([seq]))[0].numpy()
    error=float(abs(y-np.stack([mob.step(t) for t in seq])).max())
    assert error<.001
    print(json.dumps(dict(shared_32byte_spans=overlap,numpy_max_error=error),indent=2))
if __name__=='__main__': audit()
