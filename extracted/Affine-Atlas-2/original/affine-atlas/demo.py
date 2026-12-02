"""Learn on 96 unrelated random additions and add the supplied unsigned integers."""
import argparse
from atlas import Atlas
from balanced import solve
from certify import verify
from tasks import data

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('a',type=int,nargs='?',default=29)
    parser.add_argument('b',type=int,nargs='?',default=17)
    args=parser.parse_args()
    if min(args.a,args.b)<0: parser.error('use nonnegative integers')
    model=Atlas(1)
    model.update(data('add',19)[0])
    size=max(args.a.bit_length(),args.b.bit_length())+1
    x=tuple(((args.a>>i)&1)|(((args.b>>i)&1)<<1) for i in range(size))
    y=solve(model,x)
    print(sum(b<<i for i,b in enumerate(y)))
    print('Certificate:',verify(model,'add'))
