"""Execute sealed policies on prospective segments; cache is never used for timed calls."""
from study_common import *
from study_core import execute_group
from study_data import streams
import study_models as DM
import copy,argparse,time

def verify_freeze():
 from integrity import verify
 verify()
 return sha(PROTO/'freeze.json')
def restore(ds,H,seed,chronos=False):
 c=FrozenCase(ds,H,seed);p=ROOT/'development'/(stem(ds,H,seed)+('_chronos' if chronos else '')+'.json');d=json.loads(p.read_text());c.fit=d['fit'];c.tail=d['tail'];c.e.old.arr['q0']=np.array(d['q0']);c.e.old.sel['qt_gamma']=d['gamma'];return c,d

def query_for(c,S,name,m,chronos_model=None):
 if m['query']=='dlinear':return DM.query(c.a.dataset,S.H,c.a.seed)
 if m['query']=='chronos':
  return lambda X,ts:chronos_model(torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32)),None).numpy().astype(float)
 return c.query(S,name)

def run(ds,H,seed,chronos=False):
 freezehash=verify_freeze();out=ROOT/('chronos' if chronos else 'new_controls');out.mkdir(exist_ok=True);p=out/(stem(ds,H,seed)+'.json')
 if p.exists():return
 c,d=restore(ds,H,seed,chronos);model=None
 if chronos:
  from models import ChronosBackbone
  model=ChronosBackbone(H)
 rows=[];arrays={};start=time.perf_counter()
 for regime in (['clean'] if chronos else ['clean','abrupt','gradual']):
  Ss=streams(ds,H,'transfer',1024,regime=regime);N=min(s.n for s in Ss);Ss=[sliced(s,0,N) for s in Ss]
  for name,m in d['methods'].items():
   for tracker in ['qt','age']:
    case=copy.deepcopy(m['case']);pars=m[tracker]['chosen']['parameters'];case['cal']=pars if tracker=='qt' else dict(qscale=1.,gscale=1.);c.cases[name]=case;kwargs=copy.deepcopy(m['kwargs'])
    if tracker=='age':kwargs['age_interval']=pars
    q=query_for(c,Ss[0],name,m,model)
    with torch.inference_mode():o=execute_group(c,Ss,name,query=q,**kwargs)
    for k,S in enumerate(Ss):
     metrics,quality=scores(S,o['pred'][k],o['half'][k]);tag=f'{regime}|{name}|{tracker}|stream{k}'
     arrays[tag+'|quality']=quality;arrays[tag+'|decision']=o['decision'][k];arrays[tag+'|age']=o['age'][k]
     rows.append(dict(dataset=ds,H=H,seed=seed,stream=k,stream_name=S.name,regime=regime,method=name,tracker=tracker,n=S.n,**metrics,queries=int(o['control'].queries[k]),audits=int(o['control'].audits[k]),updates=int(o['control'].updates[k]),weight_drift=float(np.linalg.norm(o['control'].w[k]-o['control'].initial_w[k])),max_pending=int(o['control'].max_pending[k]),batch_loop_us_per_origin=o['elapsed_ns']/1000/(N*len(Ss)),cpu_us_per_origin=o['cpu_ns']/1000/(N*len(Ss)),development_coverage_feasible=m[tracker]['feasible']))
    print('EVAL',ds,H,seed,chronos,regime,name,tracker,flush=True)
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
 dump(p,dict(freeze_sha256=freezehash,rows=len(rows),seconds=time.perf_counter()-start,environment=environment(),scope='Actual-call batched execution on first 1024 fresh origins. Single execution times descriptive; repeated serving measurements reported separately.',output_sha256={p.with_suffix(s).name:sha(p.with_suffix(s)) for s in ['.csv','.npz']}))

def transfer(ds,H,seed):
 freezehash=verify_freeze();out=ROOT/'transfer';out.mkdir(exist_ok=True);p=out/(stem(ds,H,seed)+'.json')
 if p.exists():return
 c=FrozenCase(ds,H,seed);Ss=streams(ds,H,'transfer');N=min(s.n for s in Ss);Ss=[sliced(s,0,N) for s in Ss];rows=[];arrays={};rounds=[];c.cases['frozen_paid']=c.cases['p0.05']
 methods=['comparator','reference','full','p0','p0.05','periodic','frozen_paid'];rng=np.random.default_rng([2026121303,H,seed,DS.index(ds)])
 # One warm-up and ten paired random-order actual-call rounds; all origins retained.
 for rep in range(-1,10):
  for name in rng.permutation(methods):
   with torch.inference_mode():o=execute_group(c,Ss,name,update=name!='frozen_paid')
   if rep<0:continue
   rounds.append(dict(dataset=ds,H=H,seed=seed,rep=rep,method=name,n=N*len(Ss),elapsed_ns=o['elapsed_ns'],cpu_ns=o['cpu_ns'],us_per_origin=o['elapsed_ns']/1000/(N*len(Ss)),load1=os.getloadavg()[0]))
   if rep==0:
    for k,S in enumerate(Ss):
     m,quality=scores(S,o['pred'][k],o['half'][k]);tag=f'{name}|stream{k}';arrays[tag+'|quality']=quality;arrays[tag+'|decision']=o['decision'][k];arrays[tag+'|age']=o['age'][k]
     rows.append(dict(dataset=ds,H=H,seed=seed,stream=k,stream_name=S.name,method=name,n=S.n,first_origin=int(S.orig[0]),last_origin=int(S.orig[-1]),**m,queries=int(o['control'].queries[k]),audits=int(o['control'].audits[k]),updates=int(o['control'].updates[k]),validation_feasible=c.eligibility.get(name,c.eligibility.get('p0.05') if name=='frozen_paid' else False)))
   elif rep>0:
    for k,S in enumerate(Ss):assert np.array_equal(scores(S,o['pred'][k],o['half'][k])[1],arrays[f'{name}|stream{k}|quality'])
  print('TRANSFER',ds,H,seed,rep,flush=True)
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);pd.DataFrame(rounds).to_csv(out/(p.stem+'_timing.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
 dump(p,dict(freeze_sha256=freezehash,environment=environment(),rounds=10,tenants=len(Ss),scope='Frozen policy transfer with vectorised client bookkeeping and batched compatible calls. All available origins, one warm-up and ten actual-call rounds. Different serving implementation from the historical scalar cost estimate.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['transfer','new','chronos']);p.add_argument('--cell',nargs=3);a=p.parse_args();torch.set_num_threads(1)
 cells=[(a.cell[0],int(a.cell[1]),int(a.cell[2]))] if a.cell else [(d,h,s) for d in DS for h in ([24] if a.stage=='chronos' else [24,96]) for s in SEEDS]
 for ds,H,seed in cells:
  if a.stage=='transfer':transfer(ds,H,seed)
  else:run(ds,H,seed,a.stage=='chronos')
