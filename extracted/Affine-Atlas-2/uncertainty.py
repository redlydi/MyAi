"""Exploratory paired document bootstrap for the frozen seed-19 checkpoints."""
import json
from pathlib import Path
import numpy as np
import torch
from generate import load
from train import documents,evaluate
def main():
    torch.set_num_threads(1)
    docs=documents('data/manual.json','test')
    result={}
    for steps,paths in [(700,['weights/consensus.pt','weights/transformer.pt']),
                        (9700,['weights/affine-atlas-2-final.pt','weights/transformer-final.pt'])]:
        losses=[]
        for path in paths:
            m=load(path,'cpu')
            scores=[evaluate(m,[d],64,'cpu') for d in docs]
            losses.append(np.array([s['ce']*s['n'] for s in scores]))
        diff=losses[0]-losses[1]
        lengths=np.array([s['n'] for s in scores])
        ids=np.random.default_rng(815).integers(len(docs),size=(10000,len(docs)))
        boot=diff[ids].sum(1)/lengths[ids].sum(1)
        result[steps]=dict(delta_ce=diff.sum()/lengths.sum(),docs_won=int((diff<0).sum()),
            low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)),
            document_token_counts=lengths.tolist(),per_document_ce_difference=(diff/lengths).tolist())
    Path('results/uncertainty.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
