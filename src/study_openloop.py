"""Amendment 003: FIFO-prefix removal and deterministic complete-round resume.

Forecasting, batching, arrival generation and grids remain those of the sealed
serving implementation. This producer replaces only avoidable queue copying and
preserves the original development capacity/RNG schedule when resuming rounds.
"""
from study_serving import *
import study_serving as original
from study_evaluate import verify_freeze
import re

def remove_selected_prefix(pending,chosen):
 if not chosen:return
 selected=set(chosen);last=chosen[-1];skipped=[]
 while pending:
  request=pending.popleft()
  if request not in selected:skipped.append(request)
  if request==last:break
 pending.extendleft(reversed(skipped))

def verify_removal():
 verify_freeze();rng=np.random.default_rng(2026121312);checks=0;largest=0
 for n in [0,1,2,4,17,64,129,1024,8192]:
  for tenants in [1,4,64]:
   for batch in [1,16,64]:
    ids=np.arange(n)%tenants;queue=list(range(n));check_removal(queue,ids,batch);checks+=1;largest=max(largest,n)
 for _ in range(2000):
  n=int(rng.integers(0,4097));queue=rng.permutation(n).tolist();ids=rng.integers(0,64,n);batch=int(rng.choice([1,16,64]));check_removal(queue,ids,batch);checks+=1;largest=max(largest,n)
 dump(ROOT/'openloop-removal-verification.json',dict(passed=True,scenarios=checks,max_pending=largest,source_sha256=sha(__file__),original_serving_source_sha256=sha(original.__file__),scope='Pure queue-semantic comparison against original full-deque filtering; arbitrary request order, repeated tenant IDs, empty/short/overloaded queues. No performance result or forecast change is inferred.'))
 print('QUEUE REMOVAL VERIFIED',checks,flush=True)

def check_removal(queue,tenant_ids,batch):
 chosen=[];seen=set()
 for request in queue:
  tenant=int(tenant_ids[request])
  if tenant not in seen:chosen.append(request);seen.add(tenant)
  if len(chosen)>=batch:break
 selected=set(chosen);expected=[r for r in queue if r not in selected];pending=collections.deque(queue);remove_selected_prefix(pending,chosen)
 assert list(pending)==expected
 assert len(pending)+len(chosen)==len(queue)

def verify_amendment():
 verify_freeze()
 return sha(PROTO/'amendment-003-plan.json')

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
  remove_selected_prefix(pending,chosen)
  ids=np.array([tenant_ids[r] for r in chosen]);idx=np.array([steps[r] for r in chosen]);t0=time.perf_counter_ns()
  X=np.stack([Ss[j].X[k] for j,k in zip(ids,idx)]);T=np.array([Ss[j].orig[k] for j,k in zip(ids,idx)])
  control.step(ids,X,T,query);end=time.perf_counter_ns();finish[chosen]=end-start;service[chosen]=end-t0
 wall=time.perf_counter_ns()-start;cpu=time.process_time_ns()-cpu;done=finish>=0;response=finish[done]-arrival_ns[done]
 metrics=dict(offered=n,admitted=next_arrival,completed=int(done.sum()),unfinished=int((~done).sum()),elapsed_ns=wall,cpu_ns=cpu,max_queue=maxqueue,mean_generator_lag_ns=float(enqueue_lag[:next_arrival].mean()),throughput=float(done.sum()/(wall/1e9)),state_bytes=control.state_bytes())
 for quant in [.5,.99,.999]:metrics[f'response_p{quant*100:g}_ms']=float(np.quantile(response,quant)/1e6) if len(response) else None
 for slo in [10,50,100]:metrics[f'slo_{slo}_fraction']=float((response<=slo*1e6).sum()/n);metrics[f'goodput_{slo}']=float((response<=slo*1e6).sum()/(wall/1e9))
 return metrics,dict(arrival_ns=arrival_ns,finish_ns=finish,service_ns=service,tenant=tenant_ids,step=steps,generator_lag_ns=enqueue_lag)

def open_mixed(seed):
 out=ROOT/'openloop';out.mkdir(exist_ok=True);p=out/f'mixed_s{seed}.json'
 if p.exists():
  assert json.loads(p.read_text())['queue_amendment_sha256']==sha(PROTO/'amendment-003-plan.json');return
 c=MixedCase(seed);dev=MixedCase(seed,True);Ss=c.Ss;K=64;n=8192
 # Static development capacity for this identical eight-group workload, including dispatch.
 checkpoint=ROOT/'openloop_development_capacity'/f'mixed_s{seed}.json'
 if checkpoint.exists():
  saved=json.loads(checkpoint.read_text());assert saved['source_sha256']==sha(__file__);rate=saved['development_capacity']
 else:
  z=dev.control('comparator');start=time.perf_counter_ns()
  with torch.inference_mode():
   for i in range(128):z.step(np.arange(K),np.stack([s.X[i] for s in dev.Ss]),np.array([s.orig[i] for s in dev.Ss]),None)
  rate=K*128/((time.perf_counter_ns()-start)/1e9)
  dump(checkpoint,dict(seed=seed,development_capacity=rate,source_sha256=sha(__file__),queue_amendment_sha256=sha(PROTO/'amendment-003-plan.json'),scope='Development capacity retained for exact schedule reconstruction when resuming complete rounds.'))
 rows=[];resumed=[];rng=np.random.default_rng([2026121306,seed]);ids=np.arange(n)%K;steps=np.arange(n)//K
 for rep in range(10):
  partial=out/f'mixed_s{seed}_rep{rep}.csv'
  unit=rng.exponential(1.,n).cumsum();jobs=[(b,t,l,name) for b in [1,16,64] for t in [0,1,5] for l in [.25,.5,.75,.9,1.,1.1] for name in METHODS];order=rng.permutation(len(jobs));arrays={};rr=[]
  if partial.exists():
   assert partial.with_suffix('.npz').exists(),'Incomplete round checkpoint'
   saved=pd.read_csv(partial).to_dict('records');assert len(saved)==len(jobs);rows.extend(saved);resumed.append(rep);continue
  assert not partial.with_suffix('.npz').exists(),'Unpaired raw round file; preserve this attempt and use a new output directory'
  for ji in order:
   b,t,load,name=jobs[ji];arr=(unit/(rate*load)*1e9).astype(np.int64)
   with torch.inference_mode():metrics,a=open_run(c,Ss,name,arr,ids,steps,b,t)
   rr.append(dict(dataset='equal-eight-cell-mixture',seed=seed,rep=rep,batch=b,timeout_ms=t,load=load,method=name,development_capacity=rate,**metrics,load1=os.getloadavg()[0]))
   tag=f'{b}|{t}|{load}|{name}';arrays[tag+'|response_ns']=a['finish_ns']-a['arrival_ns'];arrays[tag+'|finished']=a['finish_ns']>=0;arrays[tag+'|service_ns']=a['service_ns'];arrays[tag+'|generator_lag_ns']=a['generator_lag_ns']
  np.savez_compressed(out/f'mixed_s{seed}_rep{rep}.npz',**arrays);pd.DataFrame(rr).to_csv(partial,index=False);rows.extend(rr);print('OPEN MIX',seed,rep,flush=True)
 pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);dump(p,dict(resumed_rounds=resumed,source_sha256=sha(__file__),original_serving_source_sha256=sha(original.__file__),queue_amendment_sha256=sha(PROTO/'amendment-003-plan.json'),environment=environment(),development_capacity=rate,tenants=64,requests=n,repetitions=10,mixture='eight original cells, eight tenants per cell, three training seeds separately; compatible reference groups dispatched separately'))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['verify','open']);args=parser.parse_args();torch.set_num_threads(1)
 if args.stage=='verify':verify_removal()
 else:
  verify_amendment()
  for seed in SEEDS:open_mixed(seed)
