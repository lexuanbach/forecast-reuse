"""Paired temporal/seed uncertainty for separately identified revision cohorts."""
from study_common import *
from scipy.stats import rankdata

def block_draws(ms,bs,block,nboot=5000,seed=2026121307):
 # list of streams, each (seed, metric, origin); identical seed and time draws for both arms.
 rng=np.random.default_rng(seed);chosen=rng.integers(0,3,(nboot,3));acc=np.zeros((nboot,6))
 for m,b in zip(ms,bs):
  assert m.shape==b.shape;z=np.concatenate([m,b],axis=1);N=z.shape[-1];length=min(block,N);nb=(N+length-1)//length;w=np.full(nb,length);w[-1]=N-length*(nb-1);cs=np.concatenate([np.zeros((3,6,1)),np.cumsum(z,axis=2)],axis=2)
  # Batch the bootstrap to keep large seasonal-block jobs below memory limits.
  for lo in range(0,nboot,100):
   hi=min(nboot,lo+100);start=rng.integers(0,N-length+1,(hi-lo,nb));end=start+w;x=((cs[:,:,end]-cs[:,:,start]).sum(3)/N).transpose(2,0,1);acc[lo:hi]+=x[np.arange(hi-lo)[:,None],chosen[lo:hi]].mean(1)/len(ms)
 return np.stack([acc[:,0]/acc[:,3]-1,acc[:,1]/acc[:,4]-1,acc[:,2]],axis=1)

def transfer():
 out=ROOT/'statistics';out.mkdir(exist_ok=True);frames=[];times=[];bands=[];cellrows=[]
 for ds in DS:
  for H in [24,96]:
   paths=[ROOT/'transfer'/f'{stem(ds,H,s)}.csv' for s in SEEDS]
   if not all(p.exists() for p in paths):continue
   f=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True);tt=pd.concat([pd.read_csv(p.with_name(p.stem+'_timing.csv')) for p in paths],ignore_index=True);frames.append(f);times.append(tt)
   z=[np.load(p.with_suffix('.npz')) for p in paths];nstreams=f.stream.nunique();stride={'ETTh1':1,'ETTm1':4,'Electricity':2,'Weather':4}[ds];season={'ETTh1':24,'ETTm1':96,'Electricity':24,'Weather':144}[ds]
   for name in ['p0','p0.05','periodic','frozen_paid']:
    methods=[np.stack([a[f'{name}|stream{k}|quality'] for a in z]) for k in range(nstreams)];base=[np.stack([a[f'comparator|stream{k}|quality'] for a in z]) for k in range(nstreams)]
    m=f[f.method==name].groupby('seed')[['mase','iscore','coverage']].mean().mean();b=f[f.method=='comparator'].groupby('seed')[['mase','iscore','coverage']].mean().mean();cost=tt.groupby(['method','seed']).us_per_origin.median().groupby('method').mean();saving=1-cost[name]/cost['comparator']
    row=dict(dataset=ds,H=H,method=name,saving=saving,mase_relative=m.mase/b.mase-1,iscore_relative=m.iscore/b.iscore-1,coverage=m.coverage,method_eligible=bool(f[f.method==name].validation_feasible.all()),comparator_eligible=bool(f[f.method=='comparator'].validation_feasible.all()))
    row['raw_pass']=bool(saving>=.15 and row['mase_relative']<=.02 and row['iscore_relative']<=.05 and row['coverage']>=.88);row['eligible_pass']=row['raw_pass'] and row['method_eligible'] and row['comparator_eligible']
    rng=np.random.default_rng(2026121308);tv=tt.pivot(index=['seed','rep'],columns='method',values='us_per_origin');a=np.stack([tv.loc[s][[name,'comparator']].to_numpy() for s in SEEDS]);draw=[]
    for j in range(5000):
     ss=rng.integers(0,3,3);rr=rng.integers(0,10,(3,10));v=np.median(a[ss[:,None],rr],axis=1).mean(0);draw.append(1-v[0]/v[1])
    row['cost_lower_9875']=float(np.quantile(draw,.0125));row['saving_lo']=float(np.quantile(draw,.025));row['saving_hi']=float(np.quantile(draw,.975))
    for label,block in [('horizon',int(np.ceil(H/stride))),('four_horizons',int(np.ceil(H/stride))*4),('season',max(int(np.ceil(H/stride)),int(np.ceil(season/stride))))]:
     draws=block_draws(methods,base,block)
     for j,metric in enumerate(['mase_relative','iscore_relative','coverage']):bands.append(dict(dataset=ds,H=H,method=name,block=block,block_rule=label,metric=metric,lo=float(np.quantile(draws[:,j],.025)),hi=float(np.quantile(draws[:,j],.975)),lower_9875=float(np.quantile(draws[:,j],.0125)),upper_9875=float(np.quantile(draws[:,j],.9875))))
     if label=='horizon':row['uncertainty_pass']=bool(row['cost_lower_9875']>=.15 and np.quantile(draws[:,0],.9875)<=.02 and np.quantile(draws[:,1],.9875)<=.05 and np.quantile(draws[:,2],.0125)>=.88)
    cellrows.append(row)
   print('STATS',ds,H,flush=True)
 if cellrows:pd.DataFrame(cellrows).to_csv(out/'transfer_cells.csv',index=False);pd.DataFrame(bands).to_csv(out/'transfer_intervals.csv',index=False);pd.concat(frames).to_csv(out/'transfer_absolute.csv',index=False);pd.concat(times).to_csv(out/'transfer_timing.csv',index=False)

def historical_seasonal():
 out=ROOT/'statistics';out.mkdir(exist_ok=True);rows=[]
 for ds in DS:
  for H in [24,96]:
   paths=[ART/'results/historical_reuse_bounded_eval'/f'{stem(ds,H,s)}_wall.json' for s in SEEDS];records=[json.loads(p.read_text()) for p in paths];zs=[np.load(p.with_suffix('.npz')) for p in paths];ns=sum(k.endswith('|origins') for k in zs[0].files);stride={'ETTh1':1,'ETTm1':4,'Electricity':2,'Weather':4}[ds];season={'ETTh1':24,'ETTm1':96,'Electricity':24,'Weather':144}[ds]
   m=[np.stack([z[f'p0.05|stream{k}|quality'] for z in zs]) for k in range(ns)];b=[np.stack([z[f'{rec["nonreuse_choice"]}|stream{k}|quality'] for z,rec in zip(zs,records)]) for k in range(ns)];draw=block_draws(m,b,max(int(np.ceil(H/stride)),int(np.ceil(season/stride))))
   for j,key in enumerate(['mase_relative','iscore_relative','coverage']):rows.append(dict(dataset=ds,H=H,metric=key,lo=float(np.quantile(draw[:,j],.025)),hi=float(np.quantile(draw[:,j],.975)),lower_9875=float(np.quantile(draw[:,j],.0125)),upper_9875=float(np.quantile(draw[:,j],.9875))))
 pd.DataFrame(rows).to_csv(out/'historical_seasonal_intervals.csv',index=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['historical','transfer']);a=p.parse_args();historical_seasonal() if a.stage=='historical' else transfer()
