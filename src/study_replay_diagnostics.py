"""Descriptive historical diagnostics; oracle comparisons never affect execution."""
from study_common import *
import historical_reuse_bounded as B,historical_reuse_adaptive as A
from scipy.stats import rankdata

def run():
 out=ROOT/'diagnostics';out.mkdir(exist_ok=True);rows=[];conditional=[];absolute=[];examples=[]
 for ds in DS:
  for H in [24,96]:
   for seed in SEEDS:
    c=FrozenCase(ds,H,seed);Ss=c.streams('test');ar=ART/'results/historical_reuse_bounded_eval'/f'{stem(ds,H,seed)}_wall.npz';z=np.load(ar)
    for k,S in enumerate(Ss):
     z=dict(z)
     for needed in set(['reference','full',c.comparator]):
      if f'{needed}|stream{k}|pred' not in z:
       with torch.inference_mode():yp,bp,_,_=B.execute(S,c.e,c.cases[needed],c.tail,c.fit,[93019,seed,H,k,1])
       z[f'{needed}|stream{k}|pred']=yp;z[f'{needed}|stream{k}|half']=bp
     for method in ['reference','full',c.comparator]:
      m,_=scores(S,z[f'{method}|stream{k}|pred'],z[f'{method}|stream{k}|half']);absolute.append(dict(dataset=ds,H=H,seed=seed,stream=k,method=method,**m))
     with torch.inference_mode():pred,half,_,ctrl=B.execute(S,c.e,c.cases['p0.05'],c.tail,c.fit,[93019,seed,H,k,1],trace=True)
     decisions=[e for e in ctrl.events if e['kind']=='decision'];reference=z[f'reference|stream{k}|pred'];lookup={int(t):i for i,t in enumerate(S.orig)};target=[];estimate=[];eps=c.cases['p0.05']['policy']['epsilon']
     for e in decisions:
      if e['eligible']:
       i=e['i'];src=lookup[e['source']];prop=A.proposal(S.X[i],reference[src],e['age'],H,S.season,c.tail);gap=(np.abs(prop-S.Y[i]).mean()-np.abs(reference[i]-S.Y[i]).mean())/S.scale;target.append(gap);estimate.append(e['score'])
       if len(examples)<1 and eps is not None and e['score']>eps and not e.get('cap_forced') and e['i']>2:
        examples.append(dict(dataset=ds,H=H,seed=seed,stream=k,event=e,first48=decisions[:48]));np.savez_compressed(out/'finite_example.npz',pred=pred[i],reference=reference[i],truth=S.Y[i],cache=reference[src],age=e['age'],epsilon=eps,score=e['score'])
     target=np.array(target);estimate=np.array(estimate);den=((target-target.mean())**2).sum();r2=float(1-((target-estimate)**2).sum()/den) if den>0 else None;auc=None;precision=None
     if eps is not None:
      positive=target>eps;n1=int(positive.sum());n0=len(positive)-n1
      if n1 and n0:auc=float((rankdata(estimate)[positive].sum()-n1*(n1+1)/2)/(n1*n0))
      selected=estimate>eps
      if selected.any():precision=float(positive[selected].mean())
     rows.append(dict(dataset=ds,H=H,seed=seed,stream=k,examples=len(target),r2=r2,auc=auc,precision=precision,updates=ctrl.updates,audits=ctrl.audits,weight_drift=float(np.linalg.norm(ctrl.w-np.array(c.fit['w']))),effective_memory=200,epsilon=eps,scope='Post-hoc full-reference oracle on visited historical cache states; policy-censored states, no learning-benefit inference'))
     err=np.abs(S.Y-pred);iscore=2*half+20*np.maximum(err-half,0);reuse=np.array([e['reuse'] for e in decisions]);age=np.array([e['age'] if e['reuse'] else 0 for e in decisions]);masks={'refresh':~reuse,'reuse':reuse,'age0':age==0,'age_0_25':(age>0)&(age/H<=.25),'age_25_50':(age/H>.25)&(age/H<=.5),'age_50_100':age/H>.5}
     for label,mask in masks.items():
      for region,hs in [('all',np.arange(H)),('last_quarter',np.arange(int(.75*H),H))]:
       if mask.any():conditional.append(dict(dataset=ds,H=H,seed=seed,stream=k,group=label,region=region,n=int(mask.sum()),coverage=float((err[mask][:,hs]<=half[mask][:,hs]).mean()),iscore=float(iscore[mask][:,hs].mean()/S.scale)))
    print('DIAG',ds,H,seed,flush=True)
 pd.DataFrame(rows).to_csv(out/'learner.csv',index=False);pd.DataFrame(conditional).to_csv(out/'conditional_intervals.csv',index=False);pd.DataFrame(absolute).to_csv(out/'absolute_accuracy.csv',index=False);dump(out/'finite_example.json',examples)
if __name__=='__main__':torch.set_num_threads(1);run()
