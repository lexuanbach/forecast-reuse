"""Actual-call scalar/vector batching and open-loop response-time measurements."""
from study_common import *
from study_core import make
import historical_serving as F
import time,argparse,resource,collections
METHODS=['comparator','full','periodic','p0','p0.05','frozen_paid']
KS=[1,4,16,64,256,1024]

def windows(c,K,L,development=False):
 original=c.streams('val' if development else 'test');out=[]
 for j in range(K):
  S=original[j%len(original)];off=int(round(j*(S.n-L)/max(K-1,1)));out.append(sliced(S,off,off+L))
 return out

def group_run(c,Ss,name,vector=True,profile=False):
 K=len(Ss);L=Ss[0].n;seeds=[[97019,c.a.seed,c.a.horizon,j] for j in range(K)];q=c.query(Ss[0],name)
 X=np.stack([s.X for s in Ss]);T=np.stack([s.orig for s in Ss]);P=np.empty((K,L,Ss[0].H));Hf=np.empty_like(P);dec=np.empty((K,L),np.int8);lat=np.empty(L,np.int64)
 t0=time.perf_counter_ns()
 if vector:
  control=make(c,Ss[0],name,K,seeds=seeds,update=name!='frozen_paid');control.scale=np.array([s.scale for s in Ss])
 else:
  tenants=[F.Tenant(S,c.e,c.cases[name],c.tail,c.fit,seeds[j]) for j,S in enumerate(Ss)]
 initialization=time.perf_counter_ns()-t0;cpu=time.process_time_ns();start=time.perf_counter_ns()
 for i in range(L):
  tick=time.perf_counter_ns()
  if vector:
   P[:,i],Hf[:,i]=control.step(np.arange(K),X[:,i],T[:,i],q,profile);dec[:,i]=(~control.last['reuse']).astype(np.int8)+2*(control.last['reuse']&control.last['audited'])
  else:
   need=[j for j,t in enumerate(tenants) if t.pre()];pred={}
   if need:pred=dict(zip(need,q(X[need,i],T[need,i])))
   for j,t in enumerate(tenants):P[j,i],Hf[j,i]=t.post(pred.get(j));dec[j,i]=F.cls_of(t.o,t.c)
  lat[i]=time.perf_counter_ns()-tick
 wall=time.perf_counter_ns()-start;cpu=time.process_time_ns()-cpu
 return dict(pred=P,half=Hf,decision=dec,latency_ns=lat,elapsed_ns=wall,cpu_ns=cpu,initialization_ns=initialization,state_bytes=control.state_bytes() if vector else sum(t.state_bytes() for t in tenants),parts=control.parts if vector else {},rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def bench(ds,H,seed,Ks=KS):
 out=ROOT/'serving';out.mkdir(exist_ok=True);p=out/(stem(ds,H,seed)+'.json')
 if p.exists():return
 c=FrozenCase(ds,H,seed);rows=[];checks=[];arrays={};rng=np.random.default_rng([2026121304,H,seed,DS.index(ds)])
 # Frozen no-update is measured in transfer; historical scalar Tenant has no no-update option.
 methods=METHODS[:-1]
 for K in Ks:
  Ss=windows(c,K,128)
  for name in methods:
   with torch.inference_mode():
    scalar=group_run(c,Ss,name,False);vec=group_run(c,Ss,name,True)
   err=float(np.max(np.abs(scalar['pred']-vec['pred'])));herr=float(np.max(np.abs(scalar['half']-vec['half'])));mis=int((scalar['decision']!=vec['decision']).sum())
   checks.append(dict(K=K,method=name,tenants_checked=K,origins_checked=128*K,prediction_max_abs=err,interval_max_abs=herr,decision_mismatches=mis))
   assert mis==0 and err<1e-6 and herr<1e-6,checks[-1]
  for rep in range(10):
   jobs=[(n,v) for n in methods for v in [False,True]]
   for ji in rng.permutation(len(jobs)):
    name,vector=jobs[ji]
    with torch.inference_mode():o=group_run(c,Ss,name,vector)
    rows.append(dict(dataset=ds,H=H,seed=seed,K=K,rep=rep,method=name,implementation='vector' if vector else 'scalar',n=K*128,elapsed_ns=o['elapsed_ns'],cpu_ns=o['cpu_ns'],us_per_origin=o['elapsed_ns']/1000/(K*128),initialization_ns=o['initialization_ns'],state_bytes=o['state_bytes'],rss_bytes=o['rss_bytes'],load1=os.getloadavg()[0]))
    arrays[f'{K}|{name}|{int(vector)}|{rep}']=o['latency_ns']
   print('BENCH',ds,H,seed,K,rep,flush=True)
  for name in methods:
   with torch.inference_mode():o=group_run(c,Ss,name,True,True)
   rows.append(dict(dataset=ds,H=H,seed=seed,K=K,rep=-1,method=name,implementation='instrumented',n=K*128,elapsed_ns=o['elapsed_ns'],cpu_ns=o['cpu_ns'],us_per_origin=o['elapsed_ns']/1000/(K*128),**{k+'_ns':v for k,v in o['parts'].items()},load1=os.getloadavg()[0]))
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays);dump(p,dict(checks=checks,environment=environment(),context='Contexts preconstructed, initialization recorded separately; end-to-end queue benchmark includes request bookkeeping. All tenants checked against scalar batched reference execution.'))

def open_run(c,Ss,name,arrival_ns,tenant_ids,steps,batch,timeout_ms,drain_seconds=30):
 """Single-process actual wall-clock FIFO server; arrivals are exogenous timestamps."""
 K=len(Ss);n=len(arrival_ns);S=Ss[0]
 if isinstance(c,MixedCase):control=c.control(name);query=None
 else:
  control=make(c,S,name,K,seeds=[[2026121305,c.a.seed,S.H,j] for j in range(K)],update=name!='frozen_paid');control.scale=np.array([s.scale for s in Ss]);query=c.query(S,name)
 pending=collections.deque();next_arrival=0;finish=np.full(n,-1,np.int64);service=np.zeros(n,np.int64);enqueue_lag=np.zeros(n,np.int64);maxqueue=0;start=time.perf_counter_ns();cpu=time.process_time_ns();deadline=start+int(arrival_ns[-1])+int(drain_seconds*1e9)
 while next_arrival<n or pending:
  now=time.perf_counter_ns();relative=now-start
  if now>=deadline:break
  while next_arrival<n and arrival_ns[next_arrival]<=relative:
   pending.append(next_arrival);enqueue_lag[next_arrival]=relative-arrival_ns[next_arrival];next_arrival+=1
  maxqueue=max(maxqueue,len(pending))
  if not pending:
   delay=(arrival_ns[next_arrival]-relative)/1e9
   if delay>0:time.sleep(delay)
   continue
  # Never execute two requests for one tenant in one batch; scan in FIFO order.
  chosen=[];seen=set()
  for r in pending:
   j=int(tenant_ids[r])
   if j not in seen:chosen.append(r);seen.add(j)
   if len(chosen)>=batch:break
  expiry=arrival_ns[pending[0]]+int(timeout_ms*1e6)
  if len(chosen)<batch and relative<expiry and next_arrival<n:
   wait=min(expiry,arrival_ns[next_arrival])-relative
   if wait>0:time.sleep(wait/1e9)
   continue
  chosen_set=set(chosen);pending=collections.deque(r for r in pending if r not in chosen_set)
  ids=np.array([tenant_ids[r] for r in chosen]);idx=np.array([steps[r] for r in chosen]);t0=time.perf_counter_ns()
  X=np.stack([Ss[j].X[k] for j,k in zip(ids,idx)]);T=np.array([Ss[j].orig[k] for j,k in zip(ids,idx)])
  control.step(ids,X,T,query);end=time.perf_counter_ns();finish[chosen]=end-start;service[chosen]=end-t0
 wall=time.perf_counter_ns()-start;cpu=time.process_time_ns()-cpu;done=finish>=0;response=finish[done]-arrival_ns[done]
 metrics=dict(offered=n,admitted=next_arrival,completed=int(done.sum()),unfinished=int((~done).sum()),elapsed_ns=wall,cpu_ns=cpu,max_queue=maxqueue,mean_generator_lag_ns=float(enqueue_lag[:next_arrival].mean()),throughput=float(done.sum()/(wall/1e9)),state_bytes=control.state_bytes())
 for quant in [.5,.99,.999]:metrics[f'response_p{quant*100:g}_ms']=float(np.quantile(response,quant)/1e6) if len(response) else None
 for slo in [10,50,100]:metrics[f'slo_{slo}_fraction']=float((response<=slo*1e6).sum()/n);metrics[f'goodput_{slo}']=float((response<=slo*1e6).sum()/(wall/1e9))
 return metrics,dict(arrival_ns=arrival_ns,finish_ns=finish,service_ns=service,tenant=tenant_ids,step=steps,generator_lag_ns=enqueue_lag)

def openloop(ds,H,seed):
 out=ROOT/'openloop';out.mkdir(exist_ok=True);p=out/(stem(ds,H,seed)+'.json')
 if p.exists():return
 c=FrozenCase(ds,H,seed);c.cases['frozen_paid']=c.cases['p0.05'];K=64;n=8192;Ss=windows(c,K,512);development=windows(c,K,128,True)
 with torch.inference_mode():cap=group_run(c,development,'comparator',True)
 rate=K*128/(cap['elapsed_ns']/1e9);rows=[];arrays={};rng=np.random.default_rng([2026121306,H,seed,DS.index(ds)])
 # Round-robin identities preserve per-stream chronology; Poisson timestamps are independent of completion.
 ids=np.arange(n)%K;steps=np.arange(n)//K
 for rep in range(10):
  unit=rng.exponential(1.,n).cumsum()
  jobs=[(b,t,l,name) for b in [1,16,64] for t in [0,1,5] for l in [.25,.5,.75,.9,1.,1.1] for name in METHODS]
  for ji in rng.permutation(len(jobs)):
   b,t,load,name=jobs[ji];arr=(unit/(rate*load)*1e9).astype(np.int64)
   with torch.inference_mode():metrics,a=open_run(c,Ss,name,arr,ids,steps,b,t)
   rows.append(dict(dataset=ds,H=H,seed=seed,rep=rep,batch=b,timeout_ms=t,load=load,method=name,development_capacity=rate,**metrics,load1=os.getloadavg()[0]))
   # Keep every raw response vector; chunk by repetition to bound memory.
   arrays[f'{b}|{t}|{load}|{name}|response_ns']=a['finish_ns']-a['arrival_ns'];arrays[f'{b}|{t}|{load}|{name}|service_ns']=a['service_ns'];arrays[f'{b}|{t}|{load}|{name}|finished']=a['finish_ns']>=0
  np.savez_compressed(out/f'{p.stem}_rep{rep}.npz',**arrays);arrays={};pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);print('OPEN',ds,H,seed,rep,flush=True)
 dump(p,dict(environment=environment(),development_capacity=rate,tenants=K,requests=n,repetitions=10,scope='Single-process Mac open-loop Poisson workload, homogeneous reference groups, 64 logical tenants. Replicated traces are not independent clients.'))
class MixedCase:
 def __init__(self,seed,development=False):
  self.seed=seed;self.groups=[];self.Ss=[]
  for ds in DS:
   for H in [24,96]:
    c=FrozenCase(ds,H,seed);c.cases['frozen_paid']=c.cases['p0.05'];ss=windows(c,8,512,development);self.groups.append((c,ss));self.Ss.extend(ss)
 def control(self,name):
  group_controls=[];queries=[]
  for g,(c,ss) in enumerate(self.groups):
   z=make(c,ss[0],name,8,seeds=[[2026121305,self.seed,ss[0].H,g,j] for j in range(8)],update=name!='frozen_paid');z.scale=np.array([s.scale for s in ss]);group_controls.append(z);queries.append(c.query(ss[0],name))
  class Mixed:
   def step(self,ids,X,T,query):
    for g in np.unique(ids//8):
     ok=ids//8==g;group_controls[g].step(ids[ok]%8,X[ok],T[ok],queries[g])
   def state_bytes(self):return sum(z.state_bytes() for z in group_controls)
  return Mixed()

def open_mixed(seed):
 out=ROOT/'openloop';out.mkdir(exist_ok=True);p=out/f'mixed_s{seed}.json'
 if p.exists():return
 c=MixedCase(seed);dev=MixedCase(seed,True);Ss=c.Ss;K=64;n=8192
 # Static development capacity for this identical eight-group workload, including dispatch.
 z=dev.control('comparator');start=time.perf_counter_ns()
 with torch.inference_mode():
  for i in range(128):z.step(np.arange(K),np.stack([s.X[i] for s in dev.Ss]),np.array([s.orig[i] for s in dev.Ss]),None)
 rate=K*128/((time.perf_counter_ns()-start)/1e9)
 rows=[];rng=np.random.default_rng([2026121306,seed]);ids=np.arange(n)%K;steps=np.arange(n)//K
 for rep in range(10):
  partial=out/f'mixed_s{seed}_rep{rep}.csv'
  if partial.exists():rows.extend(pd.read_csv(partial).to_dict('records'));continue
  unit=rng.exponential(1.,n).cumsum();jobs=[(b,t,l,name) for b in [1,16,64] for t in [0,1,5] for l in [.25,.5,.75,.9,1.,1.1] for name in METHODS];arrays={};rr=[]
  for ji in rng.permutation(len(jobs)):
   b,t,load,name=jobs[ji];arr=(unit/(rate*load)*1e9).astype(np.int64)
   with torch.inference_mode():metrics,a=open_run(c,Ss,name,arr,ids,steps,b,t)
   rr.append(dict(dataset='equal-eight-cell-mixture',seed=seed,rep=rep,batch=b,timeout_ms=t,load=load,method=name,development_capacity=rate,**metrics,load1=os.getloadavg()[0]))
   tag=f'{b}|{t}|{load}|{name}';arrays[tag+'|response_ns']=a['finish_ns']-a['arrival_ns'];arrays[tag+'|finished']=a['finish_ns']>=0;arrays[tag+'|service_ns']=a['service_ns'];arrays[tag+'|generator_lag_ns']=a['generator_lag_ns']
  np.savez_compressed(out/f'mixed_s{seed}_rep{rep}.npz',**arrays);pd.DataFrame(rr).to_csv(partial,index=False);rows.extend(rr);print('OPEN MIX',seed,rep,flush=True)
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);dump(p,dict(environment=environment(),development_capacity=rate,tenants=64,requests=n,repetitions=10,mixture='eight original cells, eight tenants per cell, three training seeds separately; compatible reference groups dispatched separately'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['bench','open']);p.add_argument('--cell',nargs=3);a=p.parse_args();torch.set_num_threads(1)
 if a.stage=='open':
  for seed in SEEDS:open_mixed(seed)
 else:
  cells=[(a.cell[0],int(a.cell[1]),int(a.cell[2]))] if a.cell else [(d,h,s) for d in DS for h in [24,96] for s in SEEDS]
  for ds,H,seed in cells:bench(ds,H,seed)
