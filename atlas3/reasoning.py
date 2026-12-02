"""Run Atlas 2's frozen supervised task suite with the new architecture."""
import argparse, os, sys
from research import build, ROOT
import tasks
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind', choices=['context','transformer'])
    parser.add_argument('--steps',type=int,default=1200)
    args=parser.parse_args()
    os.chdir(ROOT)
    (ROOT/'results').mkdir(exist_ok=True)
    tasks.LM=build
    sys.argv=['tasks.py','--kind',args.kind,'--steps',str(args.steps)]
    tasks.main()
