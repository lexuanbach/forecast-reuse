from pathlib import Path
import numpy as np,pandas as pd
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)

rows=[]
for p in (R/'serving').glob('*.npz'):
 z=np.load(p)
 for K in [1,1024]:
  for n in ['comparator','p0.05']:
   for r in range(10):
    v=z[f'{K}|{n}|1|{r}']
    for label,part in [('early',v[:64]),('late',v[64:])]:rows.append(dict(case=p.stem,K=K,method=n,rep=r,part=label,us=part.mean()/1000/K))
x=pd.DataFrame(rows);x.to_csv(O/'serving-early-late.csv',index=False)
y=x.groupby(['case','K','method','part']).us.median().groupby(['K','method','part']).mean().unstack('method');print(y);print(100*(1-y['p0.05']/y.comparator))
