"""New controls and calibration use original development only; fresh outcomes stay unopened."""
from study_common import *
from study_core import execute
from study_data import streams
import study_models as DM
import copy,time,argparse

def calibrate(S,pred,ages,q0,gamma,qscale=1.,gscale=1.,window=None,multiplier=1.):
 H=S.H;h=np.arange(H);lags=(h+S.stride)//S.stride;delta=lags*S.stride-h;q=np.array(q0)*qscale;eta=gamma*gscale*q
 half=np.empty_like(pred);sig=np.abs(np.diff(S.X[:,-49:],axis=1)).mean(1)+1e-3
 buf=[[] for _ in range(4)];lag=int(np.ceil(H/S.stride))
 for i in range(S.n):
  js=i-lags;ok=js>=0;hs=h[ok]
  if len(hs):q[hs]+=eta[hs]*((np.abs(S.X[i,-delta[ok]]-pred[js[ok],hs])>half[js[ok],hs])-.1)
  if window and i>=lag:
   k=i-lag;b=0 if ages[k]==0 else 1 if ages[k]/H<=.25 else 2 if ages[k]/H<=.5 else 3
   # Full target is matured, never fetched before k+lag.
   buf[b].append(np.abs(S.Y[k]-pred[k])/sig[k])
   if len(buf[b])>window:buf[b].pop(0)
  half[i]=np.maximum(q,0)*sig[i]
  b=0 if ages[i]==0 else 1 if ages[i]/H<=.25 else 2 if ages[i]/H<=.5 else 3
  if window and buf[b]:
   n=len(buf[b]);half[i]=np.quantile(buf[b],min(1,np.ceil(.9*(n+1))/n),axis=0,method='higher')*sig[i]*multiplier
 return half

def calibration(c,Ss,outputs,age=False):
 choices=[dict(window=w,multiplier=m) for w in [128,512,2048] for m in [1.,1.25,1.5]] if age else [dict(qscale=q,gscale=g) for q in [1.,1.25,1.5] for g in [.5,1.,2.]]
 rows=[]
 for pars in choices:
  mm=[]
  for S,o in zip(Ss,outputs):
   f=calibrate(S,o['pred'],o['age'],c.e.old.arr['q0'],c.e.old.sel['qt_gamma'],**pars);mm.append(scores(S,o['pred'],f)[0])
  rows.append(dict(parameters=pars,**{k:float(np.mean([m[k] for m in mm])) for k in mm[0]}))
 good=[r for r in rows if r['coverage']>=.88];chosen=min(good or rows,key=lambda r:r['iscore'])
 return dict(chosen=chosen,feasible=bool(good),options=rows)

def reconstruct_precision(c):
 p=ART/'results/historical_reuse_updates'/f'{stem(c.a.dataset,c.a.horizon,c.a.seed)}_wall.json';d=json.loads(p.read_text())
 def search(v):
  if isinstance(v,dict):
   if 'covariance' in v and isinstance(v['covariance'],list) and np.asarray(v['covariance']).shape==(4,4):return v['covariance']
   for z in v.values():
    r=search(z)
    if r is not None:return r
  return None
 P=search(d)
 if P is None:raise ValueError('archived ridge precision absent')
 return P

def develop(ds,H,seed,chronos=False):
 out=ROOT/'development';p=out/(stem(ds,H,seed)+('_chronos' if chronos else '')+'.json')
 if p.exists():return
 c=FrozenCase(ds,H,seed);Ss=streams(ds,H,'development',512);start=time.perf_counter();torch.set_num_threads(1);methods={}
 # Each method record gives its exact base case, initialization and runtime switches.
 for name in ['reference','full','comparator','p0','p0.05','periodic','persistence','seasonal','small']:
  methods[name]=dict(case=copy.deepcopy(c.cases[name]),kwargs={},query='compact')
 methods['frozen_paid']=dict(case=copy.deepcopy(c.cases['p0.05']),kwargs=dict(update=False),query='compact')
 for lam in [.95,1.]:methods[f'rls_{lam}']=dict(case=copy.deepcopy(c.cases['p0.05']),kwargs=dict(forgetting=lam),query='compact')
 P=reconstruct_precision(c);methods['ridge_precision']=dict(case=copy.deepcopy(c.cases['p0.05']),kwargs=dict(P0=P),query='compact')
 for threshold in [.25,.5,1.,2.,4.]:
  case=copy.deepcopy(c.cases['p0.05']);case['policy']['p']=0.;methods[f'innovation_{threshold:g}']=dict(case=case,kwargs=dict(innovation=threshold,update=False),query='compact')
 case=copy.deepcopy(c.cases['full']);case['ref']={'family':'static','route':'dlinear'};methods['dlinear']=dict(case=case,kwargs={},query='dlinear')
 # Fit horizon-dependent correction on purged original A, no fresh samples.
 full=c.streams('val');num=np.zeros(H);den=np.ones(H)
 for S in full:
  boundary=S.orig[S.n//2];idx=np.flatnonzero(S.orig+H<=boundary);idx=idx[np.linspace(0,len(idx)-1,min(2048,len(idx)),dtype=int)]
  query=c.query(S,'reference');xs=S.X[idx];ts=S.orig[idx]
  with torch.inference_mode():ref=query(xs,ts)
  for j in range(1,len(idx)):
   age=int(ts[j]-ts[j-1])
   if 0<age<H:
    innov=xs[j,-1]-ref[j-1,age-1];base=np.r_[ref[j-1,age:],np.repeat(ref[j-1,-1],age)];num+=innov*(ref[j]-base);den+=innov*innov
 gain=np.clip(num/den,-2,2);methods['horizon_correction']=dict(case=copy.deepcopy(c.cases['periodic']),kwargs=dict(gain=gain.tolist()),query='compact')
 if chronos:
  from models import ChronosBackbone
  model=ChronosBackbone(H)
  def cq(X,ts):return model(torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32)),None).numpy().astype(float)
  for name,m in methods.items():
   if name not in ['dlinear','persistence','seasonal','small','comparator','full']:m['query']='chronos'
  # Refit gap predictor and interval initialization on old A with genuine Chronos comparisons.
  XX=[];YY=[];residual=[]
  from historical_reuse_adaptive import proposal,features
  for S in full:
   boundary=S.orig[S.n//2];idx=np.flatnonzero(S.orig+H<=boundary)[:2048];Xs=S.X[idx];ts=S.orig[idx]
   with torch.inference_mode():refs=np.concatenate([cq(Xs[k:k+32],ts[k:k+32]) for k in range(0,len(idx),32)])
   residual.append(np.abs(S.Y[idx]-refs)/(np.abs(np.diff(Xs[:,-49:],axis=1)).mean(1)+1e-3)[:,None])
   for j in range(1,len(idx)):
    age=int(ts[j]-ts[j-1])
    if age<H:
     prop=proposal(Xs[j],refs[j-1],age,H,S.season,c.tail);XX.append(features(Xs[j],refs[j-1],age,H,S.scale));YY.append((np.abs(prop-S.Y[idx[j]]).mean()-np.abs(refs[j]-S.Y[idx[j]]).mean())/S.scale)
  XX=np.array(XX);mu=XX.mean(0);sd=XX.std(0)+1e-8;mu[0]=0;sd[0]=1;Z=(XX-mu)/sd;w=np.linalg.solve(Z.T@Z+np.eye(4),Z.T@YY);c.fit=dict(c.fit,mu=mu.tolist(),sd=sd.tolist(),w=w.tolist());c.e.old.arr['q0']=np.quantile(np.concatenate(residual),.9,axis=0)
  for name,m in methods.items():
   if m['query']=='chronos' and 'policy' in m['case']:m['case']['policy']['epsilon']=0.
  methods['ridge_precision']['kwargs']['P0']=np.linalg.inv(Z.T@Z+np.eye(4)).tolist()
 records={};prediction_cache={}
 for name,m in methods.items():
  c.cases[name]=m['case'];outs=[]
  for k,S in enumerate(Ss):
   qkey=(m['query'],json.dumps(m['case']['ref'],sort_keys=True),k)
   if qkey not in prediction_cache:
    q=DM.query(ds,H,seed) if m['query']=='dlinear' else cq if m['query']=='chronos' else c.query(S,name)
    with torch.inference_mode():prediction_cache[qkey]=np.concatenate([q(S.X[j:j+32],S.orig[j:j+32]) for j in range(0,S.n,32)])
   values=prediction_cache[qkey];index={int(t):i for i,t in enumerate(S.orig)}
   callback=lambda X,ts,v=values,index=index:v[[index[int(t)] for t in ts]]
   with torch.inference_mode():o=execute(c,S,name,query=callback,**m['kwargs'])
   outs.append(o)
  qt=calibration(c,Ss,outs);ag=calibration(c,Ss,outs,True)
  records[name]=dict(m,qt=qt,age=ag,development_calls=int(sum(o['control'].queries.sum() for o in outs)),origins=sum(S.n for S in Ss))
  print('DEVELOP',ds,H,seed,'chronos' if chronos else 'compact',name,flush=True)
 # Innovation selection uses only fixed-development quality and call count; actual costs are subsequently reported.
 cand=[n for n in records if n.startswith('innovation_')];good=[n for n in cand if records[n]['qt']['feasible']];pick=min(good or cand,key=lambda n:(records[n]['development_calls'],records[n]['qt']['chosen']['mase'],n))
 records['innovation']=records.pop(pick)
 for n in cand:
  if n!=pick:records.pop(n)
 dump(p,dict(dataset=ds,H=H,seed=seed,chronos=chronos,fit=c.fit,tail=c.tail,q0=c.e.old.arr['q0'],gamma=c.e.old.sel['qt_gamma'],methods=records,innovation_selected=pick,development_seconds=time.perf_counter()-start,source_sha256=sha(__file__),scope='Old development only; innovation selected by calls among coverage-feasible candidates, not claimed minimum elapsed cost.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--chronos',action='store_true');p.add_argument('--cell',nargs=3);a=p.parse_args()
 cells=[(a.cell[0],int(a.cell[1]),int(a.cell[2]))] if a.cell else [(d,h,s) for d in DS for h in ([24] if a.chronos else [24,96]) for s in SEEDS]
 for ds,H,seed in cells:develop(ds,H,seed,a.chronos)
