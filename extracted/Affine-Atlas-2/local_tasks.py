"""Local-only ablation uses the exact same synthetic examples as the LM."""
import sys
import tasks
from ablate import make
if __name__=='__main__':
    builder=make('local')
    tasks.LM=lambda name:builder(kind='atlas_edge')
    sys.argv+=['--kind','local_only']
    tasks.main()
