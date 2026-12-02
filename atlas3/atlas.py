"""Finite-context neural suffix memory. Padding symbol zero, bytes offset by one."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F

class Atlas(nn.Module):
    def __init__(self, orders=(2, 4, 8, 16), slots=1021, rank=12, width=64):
        super().__init__()
        self.orders = tuple(orders)
        self.slots = slots
        self.tables = nn.ModuleList(nn.Embedding(slots, rank) for _ in orders)
        self.embed = nn.Embedding(258, width)
        self.read = nn.Linear(rank * len(orders), width)
        self.gates = nn.Linear(width, len(orders))
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, width))
        self.out_norm = nn.LayerNorm(width)
        nn.init.normal_(self.embed.weight, std=.1)

    def addresses(self, ids):
        # Parallel doubling constructs the polynomial residue of each suffix.
        h = (ids + 1) % self.slots
        length = 1
        while length <= max(self.orders):
            if length in self.orders:
                yield h
            if length == max(self.orders):
                break
            previous = F.pad(h, (length, 0))[:, :ids.size(1)]
            h = (h + pow(257, length, self.slots) * previous) % self.slots
            length *= 2

    def forward(self, ids, state=None):
        if state is not None:
            if ids.size(1) != 1:
                raise ValueError("stream one byte at a time")
            ids = torch.cat((state.get("tail", ids[:, :0]), ids), 1)
            state["tail"] = ids[:, -(max(self.orders)-1):].clone()
        x = self.embed(ids if state is None else ids[:, -1:])
        gates = self.gates(x).sigmoid()
        values = []
        for i,(table, index) in enumerate(zip(self.tables, self.addresses(ids))):
            values.append(table(index if state is None else index[:, -1:]) * gates[..., i:i+1])
        x = x + self.read(torch.cat(values, -1))
        return F.linear(self.out_norm(x + self.ff(self.norm(x))), self.embed.weight)

class ContextAtlas(Atlas):
    """Short suffix keys plus a causal mean of preceding token embeddings."""
    def __init__(self):
        super().__init__((2,4), slots=984, rank=24)
        self.ff = nn.Sequential(nn.Linear(64,126), nn.GELU(), nn.Linear(126,64))

    def forward(self, ids, state=None):
        if state is None:
            x = self.embed(ids)
            sums = F.pad(x.cumsum(1), (0,0,1,0))
            t = torch.arange(ids.size(1), device=ids.device)
            history = (sums[:,t]-sums[:,(t-32).clamp_min(0)])/t.clamp(1,32)[None,:,None]
        else:
            if ids.size(1)!=1:
                raise ValueError("stream one byte at a time")
            x = self.embed(ids)
            past = state.get("past", ids[:,:0])
            history = self.embed(past).mean(1,keepdim=True) if past.size(1) else torch.zeros_like(x)
            state["past"] = torch.cat([past,ids],1)[:,-32:].clone()
            ids = state["past"][:,-4:]
        gates = self.gates(x).sigmoid()
        values = []
        for i,(table,key) in enumerate(zip(self.tables,self.addresses(ids))):
            values.append(table(key if state is None else key[:,-1:])*gates[...,i:i+1])
        x = x + history + self.read(torch.cat(values,-1))
        return F.linear(self.out_norm(x+self.ff(self.norm(x))),self.embed.weight)
