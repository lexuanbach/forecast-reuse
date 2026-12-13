"""Comparator-directed routing, paid reference queries, and causal backtest features."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(v,'1')
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import ops,sim
import historical_guard as G
from prep import build_stream,subset,FULL
from historical_nonlinear_features import legacy_view
from historical_reference_queue import run_queue,clock_factor,RAW_STEP_US
from bench import timeit_wall
OUT=G.ROOT/'historical_reference';EPS=[-.02,0.,.005,.01,.02,.04,.08]

def raw_features(x,H,season):
 sig=ops.scale_one(x);n=len(x);start=n-H;m=min(season,start)
 history=x[start:];persist=np.abs(history-x[start-1]).mean()
 seasonal=np.abs(history-x[start-m+np.arange(H)%m]).mean()
 f=np.array([1.,np.log(sig),persist/sig,seasonal/sig,(history.mean()-x[start-H:start].mean())/sig,x.std()/sig])
 return f,sig

def sub(S,lo,hi):
 T=subset(S,lo,hi);T.Fold=S.Fold[lo:hi];return T

def base(a):return G.stem(a,OUT)
def dest(a):return base(a).with_name(base(a).name+'_selection.json')

class Engine:
 def __init__(self,a,metadata=None):
  self.a=a;self.old=G.Engine(a);self.U=self.old.U.copy();self.metadata=metadata
  if metadata:
   self.mu=np.array(metadata['mu']);self.sd=np.array(metadata['sd']);self.U=metadata['unit_costs']
   self.wc=np.array(metadata['cascade_weights']);self.R=metadata['routes'];self.W=np.array(metadata['W0']);self.P=np.array(metadata['P0'])
   self.reference=metadata['reference'];self.timing=metadata['timing']
 def streams(self,split):
  e=self.old;S=[e.augment(build_stream(e.d,e.big,e.small,split,self.a.horizon,'clean',k,e.names,feat_norm=e.fn)) for k in range(len(e.d['eval_idx']))]
  raw=[np.stack([raw_features(x,s.H,s.season)[0] for x in s.X]) for s in S]
  if self.metadata is None:
   A=np.concatenate([f[:s.n//2] for f,s in zip(raw,S)]);self.mu=A.mean(0);self.sd=A.std(0)+1e-8;self.mu[0]=0.;self.sd[0]=1.
  for s,f in zip(S,raw):s.Fold=s.F.copy();s.F=(f-self.mu)/self.sd;s.Fraw=s.F.copy()
  return S
 def reference_out(self,S,ref):
  e=self.old;spec=ref['spec'];view=copy.copy(S)
  if ref['kind']=='newcascade':return sim.run_cascade(S,e.R,self.U,e.depth,self.wc,spec['tau'])
  if spec['family']=='static':return sim.run_static(S,spec['route'],e.R,e.U,e.depth)
  if spec['family']=='legacy_cascade':
   legacy=e.meta['legacy_cascade'];view=legacy_view(S,legacy)
   return sim.run_cascade(view,e.R,legacy['U'],e.depth,np.array(legacy['w']),spec['tau'])
  view.F=S.Fold
  return sim.run_cascade(view,e.R,e.U,e.depth,e.arr['w_casc'],spec['tau'])
 def score(self,streams,outputs,spec=None):
  variants=[(spec['qscale'],spec['gscale'])] if spec is not None else [(q,g) for q in [1.,1.25,1.5] for g in [.5,1.,2.]]
  rows=[]
  for q,g in variants:
   metrics=[]
   for S,o in zip(streams,outputs):
    pars=dict(q0=self.old.arr['q0']*q,gamma=self.old.sel['qt_gamma']*g)
    cal=sim.calibrate(S,o['yhat'],'0','qt',pars,self.U)
    m,_=G.summarize(S,o,cal,self.old.R,self.old.roll);metrics.append(m)
   rows.append(dict(qscale=q,gscale=g,**{k:float(np.mean([m[k] for m in metrics])) for k in G.KEYS}))
  feasible=[r for r in rows if r['coverage']>=.88];return min(feasible or rows,key=lambda r:r['iscore'])
 def setup(self,streams):
  e=self.old;A=[sub(s,0,s.n//2) for s in streams];B=[sub(s,s.n//2,s.n) for s in streams]
  X=np.concatenate([s.F for s in A]);small=np.concatenate([s.loss['small'] for s in A]);self.wc=ops.ridge(X,small,lam=1.)[0]
  x=streams[0].X[0];S=streams[0];phi=S.F[0]
  def feature():return (raw_features(x,S.H,S.season)[0]-self.mu)/self.sd
  measurements={}
  for name,fn in [('features',feature),('cascade_decide',lambda:ops.cascade_decide(phi,self.wc,.01))]:
   med,cv=timeit_wall(fn,2000,reps=7);self.U[name]=med;measurements[name]=dict(us=med,cv=cv)
  previous=e.prior['selected']['comparator'];oldref=dict(kind='original',spec=previous['spec'])
  oldmetrics=self.score(B,[self.reference_out(s,oldref) for s in B],oldref['spec'])
  assert max(abs(oldmetrics[k]-previous[k]) for k in G.KEYS)<1e-8
  baseline_rows=[dict(reference=oldref,feasible=previous['feasible'],**oldmetrics)]
  for tau in np.quantile(X@self.wc,np.linspace(0,1,11)):
   ref=dict(kind='newcascade',spec=dict(family='cascade',tau=float(tau)))
   m=self.score(B,[self.reference_out(s,ref) for s in B]);ref['spec'].update(qscale=m['qscale'],gscale=m['gscale'])
   good=max(G.compare(m,e.prior['full_reference']),G.compare(m,oldmetrics))<=1e-12
   baseline_rows.append(dict(reference=ref,feasible=good,**m))
  eligible=[r for r in baseline_rows if r['feasible']]
  chosen=min(eligible or baseline_rows,key=lambda r:r['c_total']);self.reference=chosen['reference']
  physical=e.R.copy()
  if self.reference['kind']=='original' and self.reference['spec']['family']=='static':
   physical=[r for r in physical if r!=self.reference['spec']['route']]
  self.R=sorted(physical,key=lambda r:sim.route_cost(e.U,r,e.depth))+['reference']
  targets=[];reference_losses=[]
  for S in A:
   prediction=self.reference_out(S,self.reference)['yhat'];loss=np.abs(S.Y-prediction).mean(1)/S.scale;reference_losses.append(loss)
   targets.append(np.stack([S.loss[r]-loss for r in self.R[:-1]],1))
  Y=np.concatenate(targets);self.W=np.stack([ops.ridge(X,Y[:,k],lam=1.)[0] for k in range(Y.shape[1])]);self.P=np.linalg.inv(X.T@X+np.eye(X.shape[1]))
  order=list(range(len(self.R)-1));last=[0];tick=[0]
  def forget():last[0]=0;return clock_factor(last,64,0,256)
  def count():tick[0]+=1;return tick[0]%16==0
  for name,fn in [('router_decide',lambda:ops.router_decide(phi,self.W,.01,order)),('rls_update',lambda:ops.rls_update(self.W[0],self.P,phi,.01,.995)),('forget',forget),('block',count)]:
   med,cv=timeit_wall(fn,2000,reps=7);measurements[name]=dict(us=med,cv=cv)
   if name in ['router_decide','rls_update']:self.U[name]=med
  self.timing=measurements
  metadata=dict(mu=self.mu.tolist(),sd=self.sd.tolist(),unit_costs=self.U,cascade_weights=self.wc.tolist(),routes=self.R,
   W0=self.W.tolist(),P0=self.P.tolist(),reference=self.reference,timing=measurements,prior_selection_sha256=e.prior_sha,
   baseline_rows=baseline_rows,original_comparator=baseline_rows[0],expanded_comparator=chosen,
   gap_scale=float(np.concatenate(reference_losses).mean()))
  return metadata,B
 def policy(self,S,spec,stream_index,splitcode):
  ref=self.reference_out(S,self.reference);T=copy.copy(S);T.preds=dict(S.preds,reference=ref['yhat']);T.loss=dict(S.loss,reference=np.abs(S.Y-ref['yhat']).mean(1)/S.scale)
  cost=ref['c_inf'].copy()
  if self.reference['kind']=='original' and self.reference['spec']['family']=='static':cost-=self.old.U['scale']
  coins=np.random.default_rng([7901,splitcode,self.a.horizon,stream_index]).random(S.n)
  o,diag,events=run_queue(T,self.R,self.U,self.old.depth,self.W,self.P,spec['eps'],spec['p'],'0',coins,
   RAW_STEP_US[self.a.dataset]*S.stride,audit=spec['audit'],block=spec['block'],block_cost=self.timing['block']['us'],
   origin_half_life=spec['half_life'],forget_cost=self.timing['forget']['us'],reference_cost=cost)
  assert diag['feasible_foreground'];return o,diag,events

def develop(a):
 start=time.time();OUT.mkdir(exist_ok=True);p=dest(a)
 if p.exists():print('Preserving',p,flush=True);return
 e=Engine(a);full=e.streams('val');meta,B=e.setup(full);rows=[]
 for block in [4,16,64]:
  for eps in EPS:
   specs=[dict(family='zero',audit='one',p=0.,half_life=None)]
   specs += [dict(family=fam,audit=fam,p=p,half_life=h) for fam in ['all','one'] for p in [.2,1.] for h in [None,256]]
   for spec in specs:
    spec.update(block=block,eps=eps*meta['gap_scale']);outputs=[e.policy(s,spec,k,0)[0] for k,s in enumerate(B)]
    m=e.score(B,outputs);spec.update(qscale=m['qscale'],gscale=m['gscale'])
    violation=max(G.compare(m,e.old.prior['full_reference']),G.compare(m,meta['original_comparator']),G.compare(m,meta['expanded_comparator']))
    rows.append(dict(spec=spec,feasible=violation<=1e-12,violation=violation,**m))
 chosen={}
 for fam in ['all','one','zero']:
  candidates=[r for r in rows if r['spec']['family']==fam];ok=[r for r in candidates if r['feasible']]
  r=min(ok,key=lambda r:r['c_total']) if ok else min(candidates,key=lambda r:(r['violation'],r['c_total']))
  chosen[fam]=dict(r,feasible=bool(ok))
 record=dict(args=vars(a),selected=chosen,metadata=meta,candidates=rows,seconds=time.time()-start,source_sha256=G.sha(__file__),
  queue_sha256=G.sha(Path(__file__).with_name('historical_reference_queue.py')),status='All development targets/features precede test; prior real streams reused; reference queries fully charged')
 p.write_text(json.dumps(record,indent=2)+'\n');p.with_suffix('.sha256').write_text(G.sha(p)+'\n')
 print('DEVELOP',a.dataset,a.horizon,a.seed,round(time.time()-start,1),{k:r['feasible'] for k,r in chosen.items()},flush=True)

def evaluate(a):
 p=dest(a);s=json.loads(p.read_text());digest=G.sha(p);assert digest==p.with_suffix('.sha256').read_text().strip()
 files=list(OUT.glob('*selection.json'));assert len(files)==24
 for f in files:assert G.sha(f)==f.with_suffix('.sha256').read_text().strip()
 if base(a).with_suffix('.json').exists():print('Preserving',base(a),flush=True);return
 start=time.time();e=Engine(a,s['metadata']);assert e.old.prior_sha==s['metadata']['prior_selection_sha256'];streams=e.streams('test');rows=[];diags=[]
 for fam,r in s['selected'].items():
  outs=[]
  for k,S in enumerate(streams):
   o,d,ev=e.policy(S,r['spec'],k,1);outs.append(o);diags.append(dict(family=fam,stream=k,**d))
  m=e.score(streams,outs,r['spec']);rows.append(dict(dataset=a.dataset,H=a.horizon,seed=a.seed,ledger='wall',family=fam,validation_feasible=r['feasible'],**{k:m[k] for k in G.KEYS}))
 for fam,key in [('comparator','original_comparator'),('expanded_comparator','expanded_comparator')]:
  r=s['metadata'][key];ref=r['reference'];outs=[e.reference_out(S,ref) for S in streams];m=e.score(streams,outs,ref['spec'])
  rows.append(dict(dataset=a.dataset,H=a.horizon,seed=a.seed,ledger='wall',family=fam,validation_feasible=r['feasible'],**{k:m[k] for k in G.KEYS}))
 df=pd.DataFrame(rows);old=pd.read_csv(G.stem(a,G.ROOT/'historical_nonlinear').with_suffix('.csv'));b=df[df.family=='comparator'].iloc[0];o=old[old.family=='comparator'].iloc[0]
 assert max(abs(b[k]-o[k]) for k in G.KEYS)<1e-8
 df.to_csv(base(a).with_suffix('.csv'),index=False)
 base(a).with_suffix('.json').write_text(json.dumps(dict(args=vars(a),seconds=time.time()-start,selection_sha256=digest,comparator_unchanged=True,diagnostics=diags,
  source_sha256=G.sha(__file__),queue_sha256=G.sha(Path(__file__).with_name('historical_reference_queue.py')),scope='Exploratory reused real tests; original thresholds unchanged'),indent=2)+'\n')
 print('EVALUATE',a.dataset,a.horizon,a.seed,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['develop','evaluate']);p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
 torch.set_num_threads(1);(develop if a.stage=='develop' else evaluate)(a)
