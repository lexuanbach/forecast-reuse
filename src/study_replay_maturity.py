"""Deterministic maturity replay; original producers unchanged."""
from pathlib import Path
import sys,inspect,json,hashlib
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)

import study_serving as S
from study_common import *

source=inspect.getsource(S.group_run).replace('def group_run(', 'def observe_run(').replace('return dict(pred=P,','return dict(updates=control.updates.copy(),pending=(control.pt>-10**11).sum(axis=1),pred=P,')
ns=dict(vars(S));exec(source,ns);observe=ns['observe_run'];rows=[];torch.set_num_threads(1)
for ds in DS:
 for H in [24,96]:
  for seed in SEEDS:
   c=FrozenCase(ds,H,seed)
   for K in S.KS:
    ss=S.windows(c,K,128)
    with torch.inference_mode():z=observe(c,ss,'p0.05',True)
    rows.append(dict(dataset=ds,H=H,seed=seed,K=K,min_scale=min(v.scale for v in ss),updates_total=int(z['updates'].sum()),updates_min=int(z['updates'].min()),updates_max=int(z['updates'].max()),updates_median=float(np.median(z['updates'])),pending_total=int(z['pending'].sum()),pending_min=int(z['pending'].min()),pending_max=int(z['pending'].max())))
   print(ds,H,seed,flush=True)
pd.DataFrame(rows).to_csv(O/'serving-maturity.csv',index=False)

