"""Recorded matching-window and comparator-correction summaries."""
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)

frames=[];qframes=[]
for p in (R/'new_timing').glob('*.csv'):
 if p.stem.endswith('_quality'):
  q=pd.read_csv(p);q['chronos']='_chronos_' in p.name;qframes.append(q)
 else:frames.append(pd.read_csv(p))
t=pd.concat(frames);t=t[t.rep>=0];q=pd.concat(qframes).groupby(['chronos','dataset','H','seed','method','tracker'],as_index=False)[['mase','iscore','coverage']].mean();t=t.groupby(['chronos','dataset','H','seed','method','tracker'],as_index=False).us_per_origin.median();d=t.merge(q);selections={}
for p in (R/'static_correction').glob('*.json'):
 z=json.loads(p.read_text());selections[(z['chronos'],z['dataset'],z['H'],z['seed'])]=z
rows=[];correction=[];missing=[]
for key,z in selections.items():
 ch,ds,H,seed=key
 for tracker in ['qt','age']:
  v=d[(d.chronos==ch)&(d.dataset==ds)&(d.H==H)&(d.seed==seed)&(d.tracker==tracker)].set_index('method')
  new=z['selected_static'][tracker]['method'];old=z['original_selected_static'][tracker]['method']
  if not len(v):continue
  for name in ['comparator','p0.05','frozen_paid','p0','periodic','innovation']:
   actual=new if name=='comparator' else name
   if actual not in v.index:continue
   a=v.loc[actual];b=v.loc[new]
   rows.append(dict(chronos=ch,dataset=ds,H=H,seed=seed,tracker=tracker,method=name,us=a.us_per_origin,static_us=b.us_per_origin,mase=a.mase,iscore=a.iscore,coverage=a.coverage,static_mase=b.mase,static_iscore=b.iscore,static_coverage=b.coverage))
  if old in v.index:
   a=v.loc['p0.05'];b=v.loc[old];c=v.loc[new];correction.append(dict(chronos=ch,dataset=ds,H=H,seed=seed,tracker=tracker,old=old,new=new,paid_us=a.us_per_origin,old_us=b.us_per_origin,new_us=c.us_per_origin,old_mase=b.mase,new_mase=c.mase,old_cov=b.coverage,new_cov=c.coverage))
  else:missing.append([*key,tracker,old])
a=pd.DataFrame(rows);a.to_csv(O/'matching-window-cases.csv',index=False);c=pd.DataFrame(correction);c.to_csv(O/'correction-timing-paired.csv',index=False)
s=[]
for (ch,tr,method),v in a[a.H==24].groupby(['chronos','tracker','method']):
 cell=v.groupby('dataset')[['mase','iscore','coverage','static_mase','static_iscore','static_coverage']].mean()
 s.append(dict(chronos=ch,tracker=tr,method=method,cost_ratio=v.us.sum()/v.static_us.sum(),mase_delta=100*(cell.mase/cell.static_mase-1).mean(),is_delta=100*(cell.iscore/cell.static_iscore-1).mean(),coverage=100*cell.coverage.mean(),static_cov=100*cell.static_coverage.mean()))
s=pd.DataFrame(s);s.to_csv(O/'matching-window-summary.csv',index=False);print(s[s.tracker=='qt'].to_string(index=False));print('MISSING ORIGINAL TIMINGS',missing)
for (ch,tr),v in c[c.H==24].groupby(['chronos','tracker']):print('CORRECTION',ch,tr,len(v),v.paid_us.sum()/v.old_us.sum(),v.paid_us.sum()/v.new_us.sum())
# Full 1024-origin quality under both static choices; all static outcomes retained.
r=[]
for ch,name in [(False,'new_controls_absolute.csv'),(True,'chronos_absolute.csv')]:
 a=pd.read_csv(R/'statistics'/name)
 if 'regime' in a:a=a[a.regime=='clean']
 a=a.groupby(['dataset','H','seed','method','tracker'],as_index=False)[['mase','iscore','coverage']].mean()
 for key,z in selections.items():
  if key[0]!=ch:continue
  _,ds,H,seed=key
  for tr in ['qt','age']:
   v=a[(a.dataset==ds)&(a.H==H)&(a.seed==seed)&(a.tracker==tr)].set_index('method');paid=v.loc['p0.05']
   for variant,field in [('original','original_selected_static'),('corrected','selected_static')]:
    n=z[field][tr]['method'];b=v.loc[n];r.append(dict(chronos=ch,dataset=ds,H=H,seed=seed,tracker=tr,variant=variant,mase=paid.mase,iscore=paid.iscore,coverage=paid.coverage,base_mase=b.mase,base_is=b.iscore,base_coverage=b.coverage,feasible=z[field][tr]['feasible']))
r=pd.DataFrame(r);r.to_csv(O/'correction-quality-cases.csv',index=False)
for key,v in r.groupby(['chronos','tracker','variant']):
 g=v.groupby(['dataset','H']).mean(numeric_only=True);passed=(g.mase/g.base_mase<=1.02)&(g.iscore/g.base_is<=1.05)&(g.coverage>=.88)
 print('QUALITY CORRECTION',key,'feasible',v.feasible.sum(),'/',len(v),'pointquality',passed.sum(),'/',len(g),'mean relative MASE',100*(g.mase/g.base_mase-1).mean())
