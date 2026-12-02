"""Reproduce the published splits and protocols from a clean working directory."""
import os,subprocess,sys
from pathlib import Path
os.chdir(Path(__file__).parent)
Path('results').mkdir(exist_ok=True)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
def run(*args,output=None):
    cmd=[sys.executable,*args]
    print(' '.join(cmd),flush=True)
    if output:
        with open('results/'+output,'w') as f: subprocess.run(cmd,check=True,env=env,stdout=f)
    else: subprocess.run(cmd,check=True,env=env)
run('benchmark.py','--models','Atlas','Affine','Lookup','Local','BiGRU','Transformer','--out','results/main.csv')
run('benchmark.py','--models','Atlas2','--out','results/refined.csv')
run('benchmark.py','--models','TableCSP','--out','results/table.csv')
run('benchmark.py','--models','Transformer','BiGRU','--steps','100000','--cap','2','--out','results/clock.csv')
for script,out in [('certify','certificates'),('diagnostics','diagnostics'),('robust','robust'),('balanced','scaling')]:
    run(script+'.py',output=out+'.json')
run('coupled.py')
run('natural.py')
