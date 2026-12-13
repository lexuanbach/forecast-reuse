from pathlib import Path
import pandas as pd,numpy as np,json
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)

x=pd.concat([pd.read_csv(p) for p in (R/'serving_quality').glob('*.csv')],ignore_index=True)
a=x[x.method=='p0.05'].set_index(['dataset','H','seed','K']);b=x[x.method=='comparator'].set_index(['dataset','H','seed','K']);z=a[['mase','iscore','coverage','eligible']].copy();z['mase_delta']=100*(a.mase/b.mase-1);z['is_delta']=100*(a.iscore/b.iscore-1);z['both_feasible']=a.eligible&b.eligible
z.to_csv(O/'serving-quality-case-contrasts.csv');ac=a.groupby(['dataset','H','K'])[['mase','iscore','coverage']].mean();bc=b.groupby(['dataset','H','K'])[['mase','iscore','coverage']].mean();cells=ac[['coverage']].copy();cells['mase_delta']=100*(ac.mase/bc.mase-1);cells['is_delta']=100*(ac.iscore/bc.iscore-1);cells['quality_pass']=(cells.mase_delta<=2)&(cells.is_delta<=5)&(cells.coverage>=.88);cells.to_csv(O/'serving-quality-cells.csv')
s=pd.read_csv(R/'statistics/serving_all.csv');s=s[(s.implementation=='vector')&(s.rep>=0)].groupby(['dataset','H','seed','K','method']).us_per_origin.median().unstack('method');s=s.join(z.both_feasible)
r=[]
for K in [1,4,16,64,256,1024]:
 q=cells.xs(K,level='K');t=s.xs(K,level='K');eligible=t[t.both_feasible];r.append(dict(K=K,quality_cells=int(q.quality_pass.sum()),mase_min=q.mase_delta.min(),mase_max=q.mase_delta.max(),is_min=q.is_delta.min(),is_max=q.is_delta.max(),cov_min=q.coverage.min()*100,cov_max=q.coverage.max()*100,feasible_cases=len(eligible),eligible_saving=100*(1-eligible['p0.05'].sum()/eligible.comparator.sum())))
pd.DataFrame(r).to_csv(O/'serving-quality-summary.csv',index=False);print(pd.DataFrame(r).to_string(index=False))
