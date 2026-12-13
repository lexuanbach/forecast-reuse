"""Isolated FGCS revision utilities; historical producers are never modified."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,datetime,platform,subprocess
import numpy as np
import pandas as pd
import torch
ART=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('P02_REVISION_RESULTS',str(ART/'results/study')))
import config as C
if os.environ.get('P02_DATA_DIR'):C.DATA=os.path.abspath(os.environ['P02_DATA_DIR'])
PROTO=ART/'protocols/study'
DS=['ETTh1','ETTm1','Electricity','Weather']
SEEDS=[0,1,2]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x),allow_nan=False)+'\n')
def environment():
 import scipy,matplotlib,importlib.metadata as im
 return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,chronos=im.version('chronos-forecasting'),cpu_count=os.cpu_count(),load=os.getloadavg(),torch_threads=torch.get_num_threads(),power=subprocess.run(['pmset','-g','custom'],capture_output=True,text=True).stdout,affinity='not controlled; macOS scheduler',blas=str(np.__config__.CONFIG))
def stem(ds,H,seed):return f'{ds}_H{H}_s{seed}'
class FrozenCase:
 def __init__(self,ds,H,seed):
  import historical_reuse_bounded as B,historical_reuse_bounded_controls as M,historical_reference as R,historical_reuse_bounded_eval as E
  self.a=SimpleNamespace(dataset=ds,horizon=H,seed=seed);a=self.a
  self.d=json.loads(B.path(a).read_text());md=json.loads(M.path(a).read_text());f=json.loads(E.FREEZE.read_text())
  def frozen(mapping,path):
   relative=str(path.relative_to(ART));suffix='/'+relative;matches=[h for name,h in mapping.items() if name==str(path) or name.replace('review_', 'historical_').replace('fgcs_revision', 'study')==relative or name.replace('review_', 'historical_').replace('fgcs_revision', 'study').endswith(suffix)]
   assert len(matches)==1;return matches[0]
  assert frozen(f['selections'],B.path(a))==sha(B.path(a))
  assert frozen(f['controls'],M.path(a))==sha(M.path(a))
  self.e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata'])
  self.cases={n:self.d['cases'][n] for n in ['reference','persistence','seasonal','small','full']}
  self.cases.update({n:self.d['selected'][n]['case'] for n in ['periodic','p0','p0.05','unbounded_p0.05']})
  self.cases.update(md['cases']);self.comparator=md['selected_nonreuse']['name'];self.cases['comparator']=self.cases[self.comparator]
  self.tail=self.d['tail'];self.fit=self.d['fit'];self.eligibility={n:self.d['selected'][n]['feasible'] for n in ['periodic','p0','p0.05','unbounded_p0.05']};self.eligibility['comparator']=md['selected_nonreuse']['feasible']
 def query(self,S,name):
  from historical_serving import BatchReference
  return BatchReference(self.e,S,self.cases[name]['ref'])
 def streams(self,split):return self.e.streams(split)
def simple_stream(y,orig,H,stride,season,scale):
 L=336; hist=max(L,H+stride);orig=np.asarray(orig,dtype=int);orig=orig[orig>=hist]
 X=np.stack([y[t-L:t] for t in orig]);Y=np.stack([y[t:t+H] for t in orig]);history=X if hist==L else np.stack([y[t-hist:t] for t in orig])
 return SimpleNamespace(orig=orig,X=X,Y=Y,history=history,H=H,stride=stride,season=season,scale=float(scale),n=len(orig))
def sliced(S,lo,hi):
 q=SimpleNamespace(**vars(S))
 for name in ['orig','X','Y','history']:
  if hasattr(S,name):setattr(q,name,getattr(S,name)[lo:hi])
 q.n=len(q.orig);return q
def scores(S,pred,half):
 err=np.abs(S.Y-pred);q=np.stack([(err/S.scale).mean(1),((2*half+20*np.maximum(err-half,0))/S.scale).mean(1),(err<=half).mean(1)],axis=0)
 return dict(mase=float(q[0].mean()),mae=float(err.mean()),iscore=float(q[1].mean()),coverage=float(q[2].mean())),q
