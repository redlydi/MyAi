"""Secondary domain shift test from CPython source, with 32-byte decontamination."""
import ast,json,sysconfig,math
from pathlib import Path
import torch
from generate import load
from train import evaluate
from model import encode,BOS,EOS

MODULES=['http/client.py','email/message.py','logging/handlers.py','unittest/case.py','xml/etree/ElementTree.py']
def prepare():
    root=Path(sysconfig.get_path('stdlib'))
    spans=set()
    manual=json.loads(Path('data/manual.json').read_text())
    for docs in manual.values():
        for _,s in docs:
            b=s.encode()
            spans.update(b[i:i+32] for i in range(len(b)-31))
    records={'docstrings':[],'code':[]}
    seen=set()
    for name in MODULES:
        src=(root/name).read_text()
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            doc=ast.get_docstring(node)
            body=node.body[1:] if doc else node.body
            lines=src.splitlines(keepends=True)
            code=''.join(lines[body[0].lineno-1:body[-1].end_lineno]) if body else ''
            for k,s in [('docstrings',doc),('code',code)]:
                if not s or len(s)<65 or s in seen:continue
                raw=s.encode()
                if any(raw[i:i+32] in spans for i in range(len(raw)-31)):continue
                seen.add(s)
                records[k].append([name+':'+node.name,s])
    Path('data/external.json').write_text(json.dumps(records))
def main():
    torch.set_num_threads(1)
    if not Path('data/external.json').exists(): prepare()
    docs=json.loads(Path('data/external.json').read_text())
    paths={'final-700':'weights/consensus.pt','final-9700':'weights/affine-atlas-2-final.pt','edge-700':'weights/atlas_edge.pt','atlas-700':'weights/atlas.pt','transformer-700':'weights/transformer.pt',
           'edge-9700':'weights/affine-atlas-2.pt','transformer-9700':'weights/transformer-final.pt','gru':'weights/gru.pt','ssm':'weights/ssm.pt'}
    results={}
    for k,path in paths.items():
        m=load(path,'cpu')
        results[k]={name:evaluate(m,[torch.tensor([BOS,*encode(s),EOS]) for _,s in rows],64,'cpu') for name,rows in docs.items()}
    Path('results/external.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
