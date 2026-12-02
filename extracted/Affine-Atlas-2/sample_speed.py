import json,time,statistics
from pathlib import Path
import torch
from generate import generate_ids,load
def main():
    torch.set_num_threads(1)
    result={}
    for k in ('consensus','transformer','ssm','gru'):
        model=load('weights/'+k+'.pt','cpu')
        rates=[]
        for i in range(6):
            tic=time.perf_counter()
            ids=generate_ids(model,'The function ',256,.8,i)
            rates.append(len(ids)/(time.perf_counter()-tic))
        result[k]=statistics.median(rates[1:])
    Path('results/sample-speed.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
