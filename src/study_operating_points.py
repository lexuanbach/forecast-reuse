from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
import os
A=Path(__file__).resolve().parents[1]
R=Path(os.environ.get('P02_REVISION_RESULTS',str(A/'results/study')))
O=R/'statistics';O.mkdir(exist_ok=True)

s=pd.read_csv(R/'statistics/serving_all.csv');s=s[s.implementation=='instrumented'].copy()
for c in ['calibration','learner','policy','reference','storage']:s[c]=s[c+'_ns']/s.n/1000
s['other']=s[['calibration','learner','policy','storage']].sum(axis=1)
a=s.groupby(['K','method'])[['other','reference']].mean();rows=[]
for k in sorted(s.K.unique()):
 p=a.loc[(k,'p0.05')];b=a.loc[(k,'comparator')];rows.append(dict(K=int(k),extra_other_us=p.other-b.other,avoided_reference_us=b.reference-p.reference))
pd.DataFrame(rows).to_csv(O/'break-even.csv',index=False)
x=pd.read_csv(R/'statistics/openloop_all.csv');x=x[(x.batch==16)&(x.timeout_ms==1)];rng=np.random.default_rng(20261213);qr=[]
for load in sorted(x.load.unique()):
 z=x[x.load==load].pivot(index=['seed','rep'],columns='method',values='response_p99_ms')
 for arm in ['p0.05','frozen_paid','p0','periodic']:
  d=(z[arm]-z.comparator).unstack('rep').sort_index().to_numpy();assert d.shape==(3,10)
  draws=[]
  for _ in range(5000):
   seeds=rng.integers(0,3,3);draws.append(np.mean([d[se,rng.integers(0,10,10)].mean() for se in seeds]))
  qr.append(dict(load=load,arm=arm,paired_mean_p99_difference_ms=d.mean(),lo=np.quantile(draws,.025),hi=np.quantile(draws,.975),positive_runs=int((d>0).sum()),offered_rate=(x[x.load==load].development_capacity*load).mean()))
pd.DataFrame(qr).to_csv(O/'paired-run-latency.csv',index=False)
y=pd.read_csv(R/'statistics/new_controls_absolute.csv');y=y[(y.method=='p0.05')&(y.tracker=='qt')]
counts=y.groupby('regime').agg(streams=('updates','size'),updates=('updates','sum'),median_updates=('updates','median'),min_updates=('updates','min'),max_updates=('updates','max'),median_drift=('weight_drift','median'))
counts.to_csv(O/'matured-updates.csv')
print('BREAK EVEN');print(pd.DataFrame(rows).to_string(index=False));print('PAIRED LATENCY');print(pd.DataFrame(qr).query("arm=='p0.05'").to_string(index=False));print('UPDATES');print(counts.to_string())
print('NEW CONTROLS')
z=pd.read_csv(R/'statistics/new_controls_paid_contrasts.csv');print(z[(z.regime=='clean')&(z.tracker=='qt')].groupby('comparison')[['mase_relative','iscore_relative']].mean().to_string())
z=pd.read_csv(R/'statistics/new_controls_cases.csv');z=z[(z.regime=='clean')&(z.method=='p0.05')];print(z.groupby('tracker').agg(coverage=('coverage','mean'),fail=('coverage',lambda v: (v<.88).sum()),iscore=('iscore','mean')).to_string())
print('DLINEAR');z=pd.read_csv(R/'statistics/dlinear_reference_cells.csv');z=z[z.method=='p0.05'];print(z[['mase_relative','iscore_relative','coverage','descriptive_saving']].agg(['min','max','mean']).to_string())
print('FAIRNESS');z=pd.read_csv(R/'statistics/fairness_cells.csv');print(z.groupby(['family','subset']).quality_pass.sum().groupby('family').agg(['min','max']).to_string())
