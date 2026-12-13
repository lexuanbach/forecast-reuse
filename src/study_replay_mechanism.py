"""Describe frozen paid decisions by reexecuting frozen reference predictions; no new selection or timing."""
from pathlib import Path
import os,sys,json,argparse,inspect,hashlib
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ART=Path(__file__).resolve().parents[1];P=ART.parent;ROOT=ART.parent.parent.parent;sys.path.insert(0,str(ART/'src'));os.chdir(ART)
import config as CFG
if os.environ.get('P02_DATA_DIR'):CFG.DATA=os.path.abspath(os.environ['P02_DATA_DIR'])
elif (ART/'data').exists():CFG.DATA=str(ART/'data')
import numpy as np,pandas as pd,torch
import historical_reuse_bounded_checks as C
import historical_reuse_bounded as B
import historical_reuse_adaptive as A
import historical_reference as R
import historical_guard as G
torch.set_num_threads(1)
source=inspect.getsource(C.oracle)
source=source.replace('if eligible:\n            shift=', 'score=None; initial=last<0\n        if eligible:\n            shift=')
source=source.replace('reuse=(spec[\'epsilon\'] is None or phi@w<=spec[\'epsilon\']) and not forced',"score=float(phi@w);reuse=(spec['epsilon'] is None or score<=spec['epsilon']) and not forced")
source=source.replace("forced=bool(forced)))", "forced=bool(forced),initial=bool(initial),age=int(age),eligible=bool(eligible),score=score))")
scope={'np':np};exec(source,scope);oracle=scope['oracle']
OUT=Path(os.environ.get('P02_REVISION_RESULTS',str(ART/'results/study')))/'mechanism';OUT.mkdir(parents=True,exist_ok=True)
rows=[];configs=[];hashes={}
for f in sorted((ART/'results/historical_reuse_bounded_eval').glob('*_wall.json')):
 d=json.loads(f.read_text());a=argparse.Namespace(**d['args']);sel=B.path(a);spec=json.loads(sel.read_text());case=d['cases']['p0.05'];e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);z=np.load(f.with_suffix('.npz'))
 for k,S in enumerate(e.streams('test')):
  with torch.inference_mode():refs,_,_,_=B.execute(S,e,d['cases']['reference'],spec['tail'],spec['fit'],[93019,a.seed,a.horizon,k,1]);paid,_,_,_=B.execute(S,e,case,spec['tail'],spec['fit'],[93019,a.seed,a.horizon,k,1])
  policy=case['policy'];cap=case.get('cap');coins=np.random.default_rng(A.seed_for(a,k,1)).random(S.n)
  v=oracle(S.orig,S.X,S.Y,refs,S.H,S.season,S.scale,spec['tail'],spec['fit'],policy,coins,cap_raw=None if cap is None else cap*S.stride)
  err=float(np.max(np.abs(v['pred']-paid)));assert err==0
  dec=v['decisions'];counts=dict(initial=0,horizon=0,cap=0,threshold=0,reuse=0,threshold_exceeded_including_overlaps=0,shared_audit_refresh=0,additional_audit_on_reuse=0)
  for q in dec:
   exceeded=q['eligible'] and policy['epsilon'] is not None and q['score']>policy['epsilon']
   counts['threshold_exceeded_including_overlaps']+=int(exceeded)
   if q['reuse']:counts['reuse']+=1
   elif q['initial']:counts['initial']+=1
   elif not q['eligible']:counts['horizon']+=1
   elif q['forced']:counts['cap']+=1
   else:assert exceeded;counts['threshold']+=1
   if q['audit']:counts['additional_audit_on_reuse' if q['reuse'] else 'shared_audit_refresh']+=1
  assert sum(counts[x] for x in ['initial','horizon','cap','threshold','reuse'])==S.n
  assert len(v['queries'])==S.n-counts['reuse']+counts['additional_audit_on_reuse']
  diag=next(x for x in d['diagnostics'] if x['method']=='p0.05' and x['stream']==k);assert diag['queries']==len(v['queries']) and diag['updates']==len(v['updates'])
  rows.append(dict(dataset=a.dataset,H=a.horizon,seed=a.seed,stream=k,n=S.n,epsilon=policy['epsilon'],cap_origins=cap,queries=len(v['queries']),updates=len(v['updates']),max_prediction_error=err,**counts))
  if a.dataset=='ETTm1' and a.horizon==96 and a.seed==0 and k==0:
   i=next(i for i,q in enumerate(dec) if q['reuse']);print('FIGURE2',i,dec[i],flush=True)
 configs.append(dict(dataset=a.dataset,H=a.horizon,seed=a.seed,reference=d['cases']['reference'],static_comparator=d['nonreuse_choice'],paid=case,tail=spec['tail'],paid_eligible=d['quality']['p0.05']['validation_feasible'],static_eligible=d['quality'][d['nonreuse_choice']]['validation_feasible']))
 for src in [f,f.with_suffix('.npz'),sel]:hashes[str(src.relative_to(ART))]=hashlib.sha256(src.read_bytes()).hexdigest()
 print(a.dataset,a.horizon,a.seed,'replayed',len(e.streams('test')),'streams',flush=True)
frame=pd.DataFrame(rows);frame.to_csv(OUT/'selected-policy-activity.csv',index=False)
(OUT/'selected-policy-configurations.json').write_text(json.dumps(configs,indent=2)+'\n')
record=dict(classification='Exclusive priority: initial cache empty, horizon unavailable, cap reached, learned threshold exceeded, otherwise reuse. Overlapping threshold exceedances counted separately.',cases=len(configs),streams=len(rows),counts={k:int(frame[k].sum()) for k in counts},maximum_prediction_error=float(frame.max_prediction_error.max()),input_sha256=hashes,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Descriptive deterministic replay of frozen policies and reexecuted reference outputs. Not new timing, training, selection or causal ablation.')
(OUT/'selected-policy-activity-summary.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({k:v for k,v in record.items() if k!='input_sha256'},indent=2))
