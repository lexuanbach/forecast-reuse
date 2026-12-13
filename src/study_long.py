"""DLinear reference and stride/horizon sensitivity with training/development-only fitting."""
from study_common import *
from study_core import execute_group
from study_data import streams,source_series
from study_develop import calibration
import study_models as DM
import copy,argparse,time

def develop(ds,H,seed):
 p=ROOT/'development'/f'{stem(ds,H,seed)}_dlinear_reference.json'
 if p.exists():return
 base=FrozenCase(ds,min(H,96),seed);S=streams(ds,H,'development',512);ref=DM.query(ds,H,seed);res=[];xx=[];yy=[]
 from historical_reuse_adaptive import proposal,features
 series,d=source_series(ds,'development')
 for _,y,lo,hi,scale in series:
  orig=np.arange(lo,(lo+hi)//2-H+1,d['stride'])[:2048];A=simple_stream(y,orig,H,d['stride'],d['season'],scale)
  with torch.inference_mode():r=np.concatenate([ref(A.X[j:j+64],A.orig[j:j+64]) for j in range(0,A.n,64)])
  sig=np.abs(np.diff(A.X[:,-49:],axis=1)).mean(1)+1e-3;res.append(np.abs(A.Y-r)/sig[:,None])
  for i in range(1,A.n):
   age=A.stride;prop=proposal(A.X[i],r[i-1],age,H,A.season,base.tail);xx.append(features(A.X[i],r[i-1],age,H,A.scale));yy.append((np.abs(prop-A.Y[i]).mean()-np.abs(r[i]-A.Y[i]).mean())/A.scale)
 X=np.array(xx);mu=X.mean(0);sd=X.std(0)+1e-8;mu[0]=0;sd[0]=1;Z=(X-mu)/sd;fit=dict(base.fit,mu=mu,sd=sd,w=np.linalg.solve(Z.T@Z+np.eye(4),Z.T@yy));q0=np.quantile(np.concatenate(res),.9,axis=0)
 base.fit=fit;base.e.old.arr['q0']=q0;base.a.horizon=H;methods={}
 for name in ['reference','p0','p0.05','periodic','persistence','seasonal']:
  case=copy.deepcopy(base.cases[name])
  if 'policy' in case:case['policy']['epsilon']=0.
  methods[name]=case
 methods['frozen_paid']=copy.deepcopy(methods['p0.05']);records={}
 for name,case in methods.items():
  base.cases[name]=case;outs=[]
  for s in S:
   if name in ['persistence','seasonal']:
    def query(X,ts,name=name,s=s):return np.repeat(X[:,-1,None],H,1) if name=='persistence' else X[:,-min(s.season,336):][:,np.arange(H)%min(s.season,336)]
   else:query=ref
   with torch.inference_mode():o=execute_group(base,[s],name,query=query,update=name!='frozen_paid')
   outs.append(dict(pred=o['pred'][0],age=o['age'][0]))
  records[name]=dict(case=case,calibration=calibration(base,S,outs))
 dump(p,dict(dataset=ds,H=H,seed=seed,fit=fit,q0=q0,tail=base.tail,gamma=base.e.old.sel['qt_gamma'],methods=records,source_sha256=sha(__file__)))
 print('DEVELOP DREF',ds,H,seed,flush=True)

def evaluate(ds,H,seed):
 from study_evaluate import verify_freeze
 freeze=verify_freeze();out=ROOT/'dlinear_reference';out.mkdir(exist_ok=True);p=out/(stem(ds,H,seed)+'.json')
 if p.exists():return
 d=json.loads((ROOT/'development'/f'{stem(ds,H,seed)}_dlinear_reference.json').read_text());c=FrozenCase(ds,min(H,96),seed);c.a.horizon=H;c.fit=d['fit'];c.tail=d['tail'];c.e.old.arr['q0']=np.array(d['q0']);c.e.old.sel['qt_gamma']=d['gamma'];ref=DM.query(ds,H,seed);rows=[];arrays={}
 for sm in [1,2,4]:
  Ss=streams(ds,H,'transfer',1024,stride_mult=sm);N=min(s.n for s in Ss);Ss=[sliced(s,0,N) for s in Ss]
  for name,m in d['methods'].items():
   c.cases[name]=dict(m['case'],cal=m['calibration']['chosen']['parameters'])
   if name in ['persistence','seasonal']:
    def q(X,ts,name=name):return np.repeat(X[:,-1,None],H,1) if name=='persistence' else X[:,-min(Ss[0].season,336):][:,np.arange(H)%min(Ss[0].season,336)]
   else:q=ref
   with torch.inference_mode():o=execute_group(c,Ss,name,query=q,update=name!='frozen_paid')
   for k,S in enumerate(Ss):
    met,quality=scores(S,o['pred'][k],o['half'][k]);rows.append(dict(dataset=ds,H=H,seed=seed,stride_multiplier=sm,stream=k,method=name,n=N,**met,queries=int(o['control'].queries[k]),us_per_origin=o['elapsed_ns']/1000/(N*len(Ss))));arrays[f'{sm}|{name}|{k}']=quality
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays);dump(p,dict(freeze_sha256=freeze,scope='Genuine DLinear reference; fixed first 1024 complete origins, inherited cap/tail, gap refitted on purged old A, three strides; single-run times descriptive.'))
 print('EVAL DREF',ds,H,seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['develop','evaluate']);a=p.parse_args();torch.set_num_threads(1)
 for ds in DS:
  for H in [24,96,192,336]:
   for seed in SEEDS:(develop if a.stage=='develop' else evaluate)(ds,H,seed)
