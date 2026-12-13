"""Join recorded quality, timing and selection results on identical workloads."""
from pathlib import Path
import json,pandas as pd,numpy as np
import os
A=Path(__file__).resolve().parents[1];R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')));O=R/'statistics/linked';O.mkdir(parents=True,exist_ok=True)
checks=[]
for p in (R/'serving').glob('*.json'):
 for c in json.loads(p.read_text())['checks']:checks.append(dict(case=p.stem,**c))
x=pd.DataFrame(checks);x.to_csv(O/'vector-checks.csv',index=False)
print('vector',len(x),x.origins_checked.sum(),x.prediction_max_abs.max(),x.interval_max_abs.max(),x.decision_mismatches.sum())
e=pd.read_csv(R.parent/'historical_reuse_bounded_stats/eligibility_cells.csv');print(e[['dataset','H','temporal_eligible','raw_four_conditions','whole_pass']].to_string(index=False))
f=pd.read_csv(R/'statistics/transfer_cells.csv');print('raw transfer',f[(f.method=='p0.05')&f.raw_pass].to_string(index=False))
d=json.loads((R/'diagnostics/finite_example.json').read_text())[0];print('example keys',d.keys());print('event',d['event']);print('first update',d.get('updates',None));(O/'example.json').write_text(json.dumps(d,indent=2))
# Same-window per-dataset controls. Corrected static choices are resolved from scientific selection records.
t=[];q=[]
for p in (R/'new_timing').glob('*.csv'):
 x=pd.read_csv(p)
 if p.stem.endswith('_quality'):x['chronos']='_chronos_' in p.name;q.append(x)
 else:t.append(x)
t=pd.concat(t);t=t[(t.rep>=0)&(t.H==24)&(t.tracker=='qt')].groupby(['chronos','dataset','H','seed','method']).us_per_origin.median()
q=pd.concat(q);q=q[(q.H==24)&(q.tracker=='qt')].groupby(['chronos','dataset','H','seed','method'])[['mase','iscore','coverage']].mean();v=q.join(t).reset_index();rows=[]
for p in (R/'static_correction').glob('*.json'):
 s=json.loads(p.read_text());ch,ds,H,seed=s['chronos'],s['dataset'],s['H'],s['seed']
 if H!=24:continue
 a=v[(v.chronos==ch)&(v.dataset==ds)&(v.seed==seed)].set_index('method');sn=s['selected_static']['qt']['method'];base=a.loc[sn]
 for name in ['static','reference','p0.05','frozen_paid','p0','periodic','innovation']:
  n=sn if name=='static' else name
  if n not in a.index:continue
  r=a.loc[n];rows.append(dict(chronos=ch,dataset=ds,H=H,seed=seed,method=name,us=r.us_per_origin,mase=r.mase,iscore=r.iscore,coverage=r.coverage,static_us=base.us_per_origin,static_mase=base.mase,static_iscore=base.iscore))
x=pd.DataFrame(rows);x.to_csv(O/'aligned-128-cases.csv',index=False);g=x.groupby(['chronos','dataset','method'])[['us','mase','iscore','coverage','static_us','static_mase','static_iscore']].mean().reset_index();g['mase_delta']=100*(g.mase/g.static_mase-1);g['is_delta']=100*(g.iscore/g.static_iscore-1);g['cost_ratio']=g.us/g.static_us;g.to_csv(O/'aligned-128-cells.csv',index=False)
z=g[(g.chronos)&(g.method=='static')];print('Chronos ETT denominator',z[z.dataset.isin(['ETTh1','ETTm1'])].us.sum()/z.us.sum())
# Join the identical K=1024 windows, quality cells, all-seed feasibility and case costs.
x=pd.concat([pd.read_csv(p) for p in (R/'serving_quality').glob('*.csv')]);x=x[x.K==1024];a=x[x.method=='p0.05'].set_index(['dataset','H','seed']);b=x[x.method=='comparator'].set_index(['dataset','H','seed']);eligible=(a.eligible&b.eligible).groupby(['dataset','H']).all();ac=a.groupby(['dataset','H'])[['mase','iscore','coverage']].mean();bc=b.groupby(['dataset','H'])[['mase','iscore','coverage']].mean();z=ac[['coverage']].copy();z['mase_delta']=100*(ac.mase/bc.mase-1);z['is_delta']=100*(ac.iscore/bc.iscore-1);z['dev_feasible']=eligible
s=pd.read_csv(R/'statistics/serving_all.csv');s=s[(s.K==1024)&(s.implementation=='vector')&(s.rep>=0)].groupby(['dataset','H','seed','method']).us_per_origin.median().unstack('method');s=s.groupby(['dataset','H']).mean();z['saving']=100*(1-s['p0.05']/s.comparator);z['quality_pass']=(z.mase_delta<=2)&(z.is_delta<=5)&(z.coverage>=.88);z['raw']=z.quality_pass&(z.saving>=15);z['both']=z.raw&z.dev_feasible;z.to_csv(O/'serving-linked-cells.csv');print(z.to_string())
print('counts',z[['quality_pass','dev_feasible','raw','both']].sum().to_dict())

# Independently reconstruct the corrected static selector from retained development scores and measured times.
selected_rows=[]
for p in sorted((R/'static_correction').glob('*.json')):
 c=json.loads(p.read_text());dev=json.loads((R/'development'/p.name).read_text())
 for tracker in ['qt','age']:
  options=[r for r in c['timings'] if r['tracker']==tracker]
  ref=dev['methods']['reference'][tracker]['chosen']
  for r in options:
   m=dev['methods'][r['method']][tracker]['chosen']
   violation=max(m['mase']/ref['mase']/1.02-1,m['iscore']/ref['iscore']/1.05-1,.88-m['coverage'])
   assert abs(violation-r['violation'])<1e-12 and (violation<=0)==r['feasible']
  good=[r for r in options if r['feasible']]
  chosen=min(good,key=lambda r:(r['us_per_origin'],r['method'])) if good else min(options,key=lambda r:(r['violation'],r['us_per_origin'],r['method']))
  assert chosen['method']==c['selected_static'][tracker]['method']
  selected_rows.append(dict(dataset=c['dataset'],H=c['H'],seed=c['seed'],chronos=c['chronos'],tracker=tracker,method=chosen['method'],feasible=chosen['feasible'],original=c['original_selected_static'][tracker]['method']))
pd.DataFrame(selected_rows).to_csv(O/'static-choice-check.csv',index=False)
print('Corrected static choices independently verified:',len(selected_rows))
