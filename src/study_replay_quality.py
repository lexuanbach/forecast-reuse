"""Deterministic quality replay of exact serving windows; no new timing claim."""
from pathlib import Path
import sys,json,hashlib
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)
out=R/'serving_quality';out.mkdir(exist_ok=True)

from study_serving import FrozenCase,windows,group_run,KS,DS,SEEDS,torch,np,pd,scores,sha
from study_common import dump
import datetime
torch.set_num_threads(1)
for ds in DS:
 for H in [24,96]:
  for seed in SEEDS:
   dest=out/f'{ds}_H{H}_s{seed}.csv'
   if dest.exists():continue
   c=FrozenCase(ds,H,seed);rows=[]
   for K in KS:
    Ss=windows(c,K,128)
    for name in ['comparator','p0.05']:
     with torch.inference_mode():z=group_run(c,Ss,name,True)
     v=[scores(s,z['pred'][j],z['half'][j])[0] for j,s in enumerate(Ss)]
     rows.append(dict(dataset=ds,H=H,seed=seed,K=K,method=name,eligible=bool(c.eligibility[name]),n=K*128,**{key:float(np.mean([r[key] for r in v])) for key in v[0]}))
   pd.DataFrame(rows).to_csv(dest,index=False);print(dest.name,flush=True)

