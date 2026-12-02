"""CPU operator counts are partial. Actual time and RSS are recorded separately."""
import json,time,resource
from pathlib import Path
import torch
from torch.nn import functional as F
from model import LM
def main():
    torch.set_num_threads(1)
    result={}
    for name in ('consensus','transformer','ssm','gru'):
        torch.manual_seed(19)
        m=LM(name)
        x=torch.randint(256,(12,65))
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        def step():
            loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        for _ in range(3):step()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            step()
        by_op={e.key:e.flops for e in prof.key_averages() if e.flops}
        tic=time.process_time()
        for _ in range(40):step()
        result[name]=dict(partial_flops=sum(by_op.values()),ops=by_op,cpu_s_per_step=(time.process_time()-tic)/40)
    Path('results/profile.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
