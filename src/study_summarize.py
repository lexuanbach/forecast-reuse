"""Descriptive summaries of sealed new studies; uncertainty never inferred from reused timing."""
from study_render import A,R,DS,read,js,static_choice
import pandas as pd,numpy as np,json
O=R/'statistics';O.mkdir(exist_ok=True)
def controls(folder):
 files=sorted((R/folder).glob('*.csv'))
 if not files:return
 raw=pd.concat([read(p) for p in files],ignore_index=True);raw['query_fraction']=raw.queries/raw.n;raw.to_csv(O/f'{folder}_absolute.csv',index=False)
 vals=['mase','mae','iscore','coverage','query_fraction','batch_loop_us_per_origin','cpu_us_per_origin','updates','weight_drift']
 grouped=raw.groupby(['dataset','H','seed','regime','tracker','method'])[vals].mean().reset_index();rows=[]
 for (ds,H,seed,regime,tracker),x in grouped.groupby(['dataset','H','seed','regime','tracker']):
  d=js(R/'development'/f'{ds}_H{H}_s{seed}{"_chronos" if folder=="chronos" else ""}.json');original=d['selected_static'][tracker];selected=static_choice(ds,H,seed,tracker,folder=='chronos');b=x[x.method==selected['method']].iloc[0];oldb=x[x.method==original['method']].iloc[0]
  for y in x.to_dict('records'):
   y.update(comparator=selected['method'],comparator_feasible=selected['feasible'],original_comparator=original['method'],original_comparator_feasible=original['feasible'],original_mase_relative=y['mase']/oldb.mase-1,original_iscore_relative=y['iscore']/oldb.iscore-1,comparison_scope='Amendment002: post-hoc comparator omission correction using old development only',mase_relative=y['mase']/b.mase-1,iscore_relative=y['iscore']/b.iscore-1,descriptive_saving=1-y['batch_loop_us_per_origin']/b.batch_loop_us_per_origin);rows.append(y)
 pd.DataFrame(rows).to_csv(O/f'{folder}_cases.csv',index=False)
 # Paired paid versus same-policy no-update and p=0 contrasts; no superiority assertion from averages.
 z=pd.DataFrame(rows);rows=[]
 for key,x in z.groupby(['dataset','H','regime','tracker']):
  x=x.groupby('method')[vals].mean();paid=x.loc['p0.05']
  for arm in ['frozen_paid','p0','periodic','innovation','horizon_correction','rls_0.95','rls_1.0','ridge_precision']:
   if arm not in x.index:continue
   b=x.loc[arm];rows.append(dict(zip(['dataset','H','regime','tracker'],key),comparison=arm,mase_relative=paid.mase/b.mase-1,iscore_relative=paid.iscore/b.iscore-1,coverage_difference=paid.coverage-b.coverage,query_difference=paid.query_fraction-b.query_fraction,paid_coverage=paid.coverage))
 pd.DataFrame(rows).to_csv(O/f'{folder}_paid_contrasts.csv',index=False)

def long():
 fs=list((R/'dlinear_reference').glob('*.csv'))
 if not fs:return
 x=pd.concat([read(p) for p in fs],ignore_index=True);x['query_fraction']=x.queries/x.n;x.to_csv(O/'dlinear_reference_absolute.csv',index=False)
 x=x.groupby(['dataset','H','seed','stride_multiplier','method'])[['mase','mae','iscore','coverage','query_fraction','us_per_origin']].mean().reset_index();rows=[]
 for keys,z in x.groupby(['dataset','H','stride_multiplier']):
  z=z.groupby('method').mean(numeric_only=True);b=z.loc['reference']
  for name,y in z.iterrows():rows.append(dict(zip(['dataset','H','stride_multiplier'],keys),method=name,mase=y.mase,mae=y.mae,coverage=y.coverage,iscore=y.iscore,query_fraction=y.query_fraction,mase_relative=y.mase/b.mase-1,iscore_relative=y.iscore/b.iscore-1,descriptive_saving=1-y.us_per_origin/b.us_per_origin))
 pd.DataFrame(rows).to_csv(O/'dlinear_reference_cells.csv',index=False)

def fairness():
 fs=list((R/'fairness').glob('*.csv'))
 if not fs:return
 x=pd.concat([read(p) for p in fs],ignore_index=True);x['query_fraction']=x.queries/x.n;x.to_csv(O/'fairness_absolute.csv',index=False)
 vals=['mase','iscore','coverage','query_fraction'];x=x.groupby(['dataset','H','seed','subset','family'])[vals].mean().reset_index();rows=[]
 for keys,z in x.groupby(['subset','dataset','H']):
  z=z.groupby('family')[vals].mean();b=z.loc['static']
  for name,y in z.iterrows():rows.append(dict(zip(['subset','dataset','H'],keys),family=name,mase_relative=y.mase/b.mase-1,iscore_relative=y.iscore/b.iscore-1,coverage=y.coverage,query_fraction=y.query_fraction,quality_pass=bool(y.mase<=1.02*b.mase and y.iscore<=1.05*b.iscore and y.coverage>=.88)))
 pd.DataFrame(rows).to_csv(O/'fairness_cells.csv',index=False)

def serving():
 fs=list((R/'serving').glob('*.csv'))
 if not fs:return
 x=pd.concat([read(p) for p in fs],ignore_index=True);x.to_csv(O/'serving_all.csv',index=False);rows=[]
 for K,z in x[x.rep>=0].groupby('K'):
  tab=z.pivot(index=['dataset','H','seed','rep'],columns=['implementation','method'],values='us_per_origin').sort_index();base=tab[('vector','comparator')];rng=np.random.default_rng(4100+int(K))
  for imp,name in tab.columns:
   a=tab[(imp,name)].to_numpy().reshape(8,3,10);b=base.to_numpy().reshape(8,3,10);point=1-np.median(a,axis=2).mean()/np.median(b,axis=2).mean();draw=[]
   for _ in range(5000):
    ss=rng.integers(0,3,(8,3));rr=rng.integers(0,10,(8,3,10));cells=np.arange(8)[:,None,None];aa=a[cells,ss[:,:,None],rr];bb=b[cells,ss[:,:,None],rr];draw.append(1-np.median(aa,axis=2).sum()/np.median(bb,axis=2).sum())
   zz=z[(z.implementation==imp)&(z.method==name)];rows.append(dict(K=K,implementation=imp,method=name,us_per_origin=float(np.median(a,axis=2).mean()),saving=point,lo=np.quantile(draw,.025),hi=np.quantile(draw,.975),cpu_us_per_origin=float((zz.cpu_ns/1000/zz.n).mean()),state_bytes_per_tenant=float((zz.state_bytes/zz.K).max()),rss_max_bytes=float(zz.rss_bytes.max()),load_min=float(zz.load1.min()),load_max=float(zz.load1.max())))
 pd.DataFrame(rows).to_csv(O/'serving_summary.csv',index=False)
 pools={}
 for p in sorted((R/'serving').glob('*.npz')):
  z=np.load(p)
  for key in z.files:pools.setdefault(key.rsplit('|',1)[0],[]).append(z[key])
 rows=[]
 for key,arrays in pools.items():
  K,name,vector=key.split('|');v=np.concatenate(arrays)/1000;rows.append(dict(K=int(K),method=name,implementation='vector' if vector=='1' else 'scalar',ticks=len(v),p50_us=np.quantile(v,.5),p99_us=np.quantile(v,.99),p999_us=np.quantile(v,.999)))
 pd.DataFrame(rows).to_csv(O/'serving_pooled_ticks.csv',index=False)

def openloop():
 fs=list((R/'openloop').glob('mixed_s*_rep*.csv'))
 if not fs:return
 x=pd.concat([read(p) for p in fs],ignore_index=True);x.to_csv(O/'openloop_all.csv',index=False);pools={};service_pools={}
 for p in sorted((R/'openloop').glob('mixed_s*_rep*.npz')):
  with np.load(p) as z:
   for key in z.files:
    if key.endswith('|response_ns'):
     tag=key.rsplit('|',1)[0];done=z[tag+'|finished'];pools.setdefault(tag,[]).append(z[key][done]);service_pools.setdefault(tag,[]).append(z[tag+'|service_ns'][done])
 rows=[];cdf={}
 for key,arr in pools.items():
  b,t,l,name=key.split('|');b=int(b);t=int(t);l=float(l);z=x[(x.batch==b)&(x.timeout_ms==t)&(x.load==l)&(x.method==name)];v=np.concatenate(arr)/1e6;elapsed=z.elapsed_ns.sum()/1e9;row=dict(batch=b,timeout_ms=t,load=l,method=name,requests=int(z.offered.sum()),completed=int(z.completed.sum()),unfinished=int(z.unfinished.sum()),p50_ms=np.quantile(v,.5),p99_ms=np.quantile(v,.99),p999_ms=np.quantile(v,.999),offered_rate=float((z.development_capacity*z.load).mean()),throughput=float(z.completed.sum()/elapsed),max_queue=int(z.max_queue.max()),generator_lag_ms=float(z.mean_generator_lag_ns.mean()/1e6))
  service=np.concatenate(service_pools[key])/1e6
  row.update(service_p50_ms=float(np.quantile(service,.5)),service_p99_ms=float(np.quantile(service,.99)),service_p999_ms=float(np.quantile(service,.999)),admitted=int(z.admitted.sum()),generator_lag_ms=float((z.mean_generator_lag_ns*z.admitted).sum()/z.admitted.sum()/1e6),cpu_seconds=float(z.cpu_ns.sum()/1e9),wall_seconds=float(elapsed),cpu_to_wall=float(z.cpu_ns.sum()/z.elapsed_ns.sum()))
  for slo in [10,50,100]:row[f'slo_{slo}_fraction']=float((v<=slo).sum()/z.offered.sum());row[f'goodput_{slo}']=float((v<=slo).sum()/elapsed)
  row.update(p99_run_min=float(z['response_p99_ms'].min()),p99_run_max=float(z['response_p99_ms'].max()));rows.append(row)
  if b==16 and t==1 and l in [.5,1.]:cdf[key]=np.quantile(v,np.linspace(0,1,1001))
 pd.DataFrame(rows).to_csv(O/'openloop_pooled.csv',index=False);np.savez_compressed(O/'openloop_cdf_quantiles.npz',**cdf)
 # Capacity is the largest MEASURED offered rate whose pooled SLO attainment is >=99%; no extrapolation.
 z=pd.DataFrame(rows);cap=[]
 for (b,t,name),g in z.groupby(['batch','timeout_ms','method']):
  for slo in [10,50,100]:
   ok=g[g[f'slo_{slo}_fraction']>=.99];cap.append(dict(batch=b,timeout_ms=t,method=name,slo_ms=slo,capacity_observed=float(ok.offered_rate.max()) if len(ok) else 0.,status='measured grid maximum; not saturation capacity' if len(ok) else 'no tested load reaches 99%'))
 pd.DataFrame(cap).to_csv(O/'openloop_capacity.csv',index=False)
if __name__=='__main__':
 for folder in ['new_controls','chronos']:controls(folder)
 long();fairness();serving();openloop();print('Summaries complete')
