"""Freeze disjoint Python manual topics and remove duplicate paragraphs."""
from pathlib import Path
import hashlib,json,re
from pydoc_data.topics import topics
from model import BOS,EOS
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def main():
    seen=set()
    by_split={}
    order=sorted(topics,key=digest)
    for name,keys in [('test',order[:10]),('val',order[10:18]),('train',order[18:])]:
        docs=[]
        for key in keys:
            paragraphs=[]
            for p in re.split(r'\n\s*\n',topics[key].strip()):
                norm=' '.join(p.lower().split())
                if norm and norm not in seen:
                    seen.add(norm)
                    paragraphs.append(p)
            if paragraphs: docs.append([key,'\n\n'.join(paragraphs)])
        by_split[name]=docs
    # Cut source documents at every start of a matching 32-byte span.
    # ASCII spans are the common case; slicing bytes also covers UTF-8.
    forbidden=set()
    for name in ('test','val','train'):
        kept=[]
        for key,s in by_split[name]:
            raw=s.encode()
            boundaries=[i+16 for i in range(len(raw)-31) if raw[i:i+32] in forbidden]
            for j,(lo,hi) in enumerate(zip([0]+boundaries,boundaries+[len(raw)])):
                if hi-lo>=65:
                    fragment=raw[lo:hi].decode(errors='ignore')
                    kept.append([f'{key}.{j}',fragment])
        spans=set()
        for _,s in kept:
            raw=s.encode()
            spans.update(raw[i:i+32] for i in range(len(raw)-31))
        assert not spans.intersection(forbidden)
        forbidden.update(spans)
        by_split[name]=kept
    Path('data/manual.json').write_text(json.dumps(by_split,ensure_ascii=False))
if __name__=='__main__': main()
