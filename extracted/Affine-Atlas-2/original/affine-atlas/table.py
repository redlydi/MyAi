"""Finite extensional two-site constraints with exact dynamic programming."""
from collections import defaultdict


class TableCSP:
    def __init__(self,width):
        self.width=width
        self.rules=defaultdict(set)
        self.archive={}
    def fit(self,rows,keep=False):
        for x,y in rows:
            if keep: self.archive[x]=y
            for a,b,u,v in zip((16,)+x,x+(16,),(0,)+y,y+(0,)):
                edge=(a==16,b==16)
                for key in [(edge,a,b),(edge,a,None),(edge,None,b),(edge,None,None)]:
                    self.rules[key].add((u,v))
    def predict(self,x):
        if x in self.archive: return self.archive[x]
        frontier={0}
        parents=[]
        for a,b in zip((16,)+x,x+(16,)):
            edge=(a==16,b==16)
            relation=self.rules.get((edge,a,b))
            if relation is None:
                allpairs=self.rules.get((edge,None,None),set())
                relation=self.rules.get((edge,a,None),allpairs) & self.rules.get((edge,None,b),allpairs)
            pred={}
            for u,v in sorted(relation):
                if u in frontier: pred.setdefault(v,u)
            frontier=pred.keys()
            parents.append(pred)
        if 0 not in frontier: return None
        state=0
        out=[]
        for pred in reversed(parents[1:]):
            state=pred[state]
            out.append(state)
        return tuple(reversed(out))
