"""Equivalence and causal checks for the new vector state, against historical scalar code."""
from study_common import *
from study_core import *
import argparse

def verify(quick=False):
 import historical_reuse_bounded as B
 torch.set_num_threads(1);rows=[]
 for ds,H,seed in ([('ETTh1',24,0)] if quick else [(d,h,s) for d in DS for h in [24,96] for s in SEEDS]):
  c=FrozenCase(ds,H,seed);streams=c.streams('test')
  for k,S in enumerate(streams):
   S=sliced(S,0,min(256,S.n));coins=[93019,seed,H,k,1]
   for name in ['comparator','reference','full','p0','p0.05','periodic','unbounded_p0.05']:
    with torch.inference_mode():
     p,f,_,ctrl=B.execute(S,c.e,c.cases[name],c.tail,c.fit,coins)
     v=execute(c,S,name,seeds=[coins]);pdiff=float(np.max(np.abs(p-v['pred'])));fdiff=float(np.max(np.abs(f-v['half'])))
    assert pdiff<1e-8 and fdiff<1e-8,(ds,H,seed,name,pdiff,fdiff)
    if ctrl is not None:assert ctrl.queries==v['control'].queries[0] and ctrl.updates==v['control'].updates[0]
    cut=73;short=sliced(S,0,cut)
    with torch.inference_mode():u=execute(c,short,name,seeds=[coins])
    assert np.array_equal(u['pred'],v['pred'][:cut]) and np.array_equal(u['half'],v['half'][:cut])
    rows.append(dict(dataset=ds,H=H,seed=seed,stream=k,method=name,max_prediction_difference=pdiff,max_interval_difference=fdiff,queries=int(v['control'].queries[0]),updates=int(v['control'].updates[0]),prefix_invariant=True))
  print('VERIFIED',ds,H,seed,flush=True)
 dump(ROOT/('verify_quick.json' if quick else 'verify.json'),dict(passed=True,rows=rows,source=sha(__file__)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--quick',action='store_true');verify(p.parse_args().quick)
