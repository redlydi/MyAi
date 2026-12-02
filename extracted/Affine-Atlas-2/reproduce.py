"""Reproduce the measured research conditions using frozen data, serial execution."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
def run(script,*args):
    subprocess.run([sys.executable,script,*map(str,args)],check=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--section',choices=['language','long','million','controls','tasks','checks','all'],default='checks')
    args=p.parse_args()
    def active(section):return args.section in ('all',section)
    with tempfile.TemporaryDirectory() as tmp:
        if active('language'):
            for k,stem in [('consensus','consensus'),('atlas_edge','edge'),('atlas','atlas'),('transformer','transformer'),('ssm','ssm'),('gru','gru')]:
                for seed in ((19,) if k in ('gru','ssm') else (19,53,97)):
                    out=f'weights/{k}.pt' if seed==19 else f'{tmp}/{k}-{seed}.pt'
                    run('train.py','--kind',k,'--steps',700,'--seed',seed,'--out',out,'--metrics',f'results/{stem}-{seed}.json')
        if active('long'):
            for k,stem,filename in [('consensus','consensus','affine-atlas-2-final'),('atlas_edge','edge','affine-atlas-2'),('atlas','atlas','atlas-final'),('transformer','transformer','transformer-final')]:
                run('train.py','--resume',f'weights/{k}.pt','--steps',9000,'--out',f'weights/{filename}.pt','--metrics',f'results/{stem}-final.json')
        if active('million'):
            cfg=json.loads(Path('configs/1m.json').read_text())
            for kind,name,weight in [('consensus','final','affine-atlas-2-1m'),('atlas_edge','atlas','atlas-1m'),('transformer','transformer','transformer-1m')]:
                cfg['kind']=kind
                config=Path(tmp)/'config.json'
                config.write_text(json.dumps(cfg))
                run('train.py','--config',config,'--steps',2000,'--out',f'weights/{weight}.pt','--metrics',f'results/pilot-1m-{name}.json')
        if active('controls'):
            for ctrl in ['local','flat','transformer_edges']:
                for seed in (19,53,97):
                    run('ablate.py',ctrl,'--kind','transformer' if ctrl=='transformer_edges' else 'atlas_edge','--seed',seed,'--steps',700,'--out',f'{tmp}/control.pt','--metrics',f'results/control-{ctrl}-{seed}.json')
            for k,stem in [('consensus','consensus'),('atlas_edge','edge'),('atlas','atlas'),('transformer','transformer')]:
                run('train.py','--kind',k,'--cpu-seconds',12,'--steps',10000,'--out',f'{tmp}/budget.pt','--metrics',f'results/budget-{stem}.json')
        if active('tasks'):
            for k in ('consensus','atlas_edge','atlas','transformer','gru','ssm'):
                for n in ((1024,) if k in ('gru','ssm') else (1024,64)):
                    run('tasks.py','--kind',k,'--train-size',n)
            run('local_tasks.py')
            run('tape.py')
            run('legacy_compare.py')
        if active('checks'):
            for script in ('verify','scale','linear_read','systems','work_profile','sample_speed','external','uncertainty','robustness'):
                run(script+'.py')
            run('parallel_decode.py','--save','results/parallel.json')
if __name__=='__main__':main()
