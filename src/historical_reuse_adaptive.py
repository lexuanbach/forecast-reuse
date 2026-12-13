"""Paid adaptive output refresh: causal learner and validation-only development."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,platform
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import torch
import ops,sim
import historical_guard as G
import historical_reference as R
import historical_reuse_tail as T
import historical_reuse_runtime as V
from historical_cheaproutes import seasonal

OUT=G.ROOT/'historical_reuse_adaptive'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_adaptive.md'
PERIODS=[1,2,4,8,16,32,64]
EPS=[-.02,0.,.01,.02,.04,.08,None]
RATES=[0.,.05,.2,1.]

def proposal(x,cache,age,H,season,c):
    keep=H-age;shift=c['correction']*(x[-1]-cache[age-1]);pred=np.empty(H)
    pred[:keep]=cache[age:]+shift
    if c['tail']=='hold':pred[keep:]=cache[-1]+shift
    else:
        s=seasonal(x,H,season);pred[keep:]=s[keep:] if c['tail']=='seasonal' else cache[-1]+shift+s[keep:]-s[keep-1]
    return pred

def features(x,cache,age,H,scale):
    innovation=(x[-1]-cache[age-1])/scale
    return np.array([1.,age/H,innovation,abs(innovation)])

class Controller:
    def __init__(self,H,season,scale,query,tail,fit,spec,rngseed,trace=False):
        self.H=H;self.season=season;self.scale=scale;self.query=query;self.tail=tail;self.spec=spec
        self.mu=np.array(fit['mu']);self.sd=np.array(fit['sd']);self.w=np.array(fit['w']);self.P=np.eye(4)
        self.rng=np.random.default_rng(rngseed);self.pending=deque();self.cache=None;self.origin=None;self.i=0
        self.trace=trace;self.events=[];self.queries=0;self.updates=0;self.audits=0;self.max_pending=0
        self.last_choice=1;self.last_audited=False
    def __call__(self,x,t):
        t=int(t)
        while self.pending and self.pending[0][0]+self.H<=t:
            origin,index,phi,cached,ref=self.pending.popleft();age=t-origin
            assert self.H<=age<=len(x)
            truth=x[-age:None if age==self.H else self.H-age]
            assert len(truth)==self.H
            gap=float((np.abs(cached-truth).mean()-np.abs(ref-truth).mean())/self.scale)
            before=self.w.copy() if self.trace else None
            self.w,self.P=ops.rls_update(self.w,self.P,phi,gap,.995);self.updates+=1
            if self.trace:self.events.append(dict(kind='update',i=self.i,t=t,origin=origin,index=index,phi=phi.tolist(),gap=gap,w_before=before.tolist(),w_after=self.w.tolist(),P_after=self.P.tolist()))
        coin=float(self.rng.random());age=self.H if self.origin is None else t-self.origin
        eligible=self.cache is not None and 0<age<self.H
        cached=None;phi=None;score=None
        if eligible:
            cached=proposal(x,self.cache,age,self.H,self.season,self.tail)
            phi=(features(x,self.cache,age,self.H,self.scale)-self.mu)/self.sd
            score=float(phi@self.w);reuse=self.spec['epsilon'] is None or score<=self.spec['epsilon']
        else:reuse=False
        audited=eligible and coin<self.spec['p'];ref=None
        if not reuse or audited:ref=self.query(x,t);self.queries+=1
        source=self.origin
        if reuse:pred=cached
        else:pred=ref;self.cache=ref.copy();self.origin=t
        if audited:
            self.pending.append((t,self.i,phi.copy(),cached.copy(),ref.copy()));self.audits+=1
            self.max_pending=max(self.max_pending,len(self.pending))
        self.last_choice=int(not reuse);self.last_audited=bool(audited)
        if self.trace:self.events.append(dict(kind='decision',i=self.i,t=t,source=source,age=age,eligible=eligible,coin=coin,score=score,reuse=bool(reuse),audited=bool(audited),query=bool(not reuse or audited),cache_source=self.origin,pending=len(self.pending),w=self.w.tolist()))
        self.i+=1
        return pred

def seed_for(a,k,splitcode):return [93019,a.seed,a.horizon,k,splitcode]

def execute(S,e,case,tail,fit,rngseed,trace=False,reference_callback=None):
    query=reference_callback if reference_callback is not None else V.Reference(e,S,case['ref'])
    control=None;reuse_spec=None
    if case['kind']=='adaptive':control=Controller(S.H,S.season,S.scale,query,tail,fit,case['policy'],rngseed,trace);query=control
    elif case['kind']=='periodic':reuse_spec=dict(tail,period=case['period'])
    cal=case['cal'] or dict(qscale=1.,gscale=1.)
    online=V.Online(S.H,S.stride,S.season,e.old.arr['q0']*cal['qscale'],e.old.sel['qt_gamma']*cal['gscale'],query,reuse_spec)
    pred=np.empty((S.n,S.H));half=np.empty_like(pred)
    start=time.perf_counter_ns()
    for i,t in enumerate(S.orig):pred[i],half[i]=online.step(S.X[i],t)
    elapsed=(time.perf_counter_ns()-start)/1000
    return pred,half,elapsed,control

def warm_start(a,e,streams,tail,refspec):
    start=time.time();X=[];Y=[];rows=[];refm=[];maxdiff=0.
    for k,S in enumerate(streams):
        mid=S.n//2;first_B=int(S.orig[mid]);end=int(np.searchsorted(S.orig+S.H,first_B,side='right'));A=R.sub(S,0,end)
        ref=V.Reference(e,A,refspec)
        pred=np.stack([ref(x,t) for x,t in zip(A.X,A.orig)])
        old=e.reference_out(A,dict(kind='original',spec=refspec))['yhat'];maxdiff=max(maxdiff,float(np.max(np.abs(pred-old))));assert maxdiff<1e-4
        refm.append(float(np.abs(pred-A.Y).mean()/A.scale));seen=set();count=0
        for period in PERIODS:
            last=None
            for i,t in enumerate(A.orig):
                age=A.H if last is None else int(t-A.orig[last])
                if last is not None and 0<age<A.H and (i,last) not in seen:
                    cand=proposal(A.X[i],pred[last],age,A.H,A.season,tail)
                    X.append(features(A.X[i],pred[last],age,A.H,A.scale));Y.append(float((np.abs(cand-A.Y[i]).mean()-np.abs(pred[i]-A.Y[i]).mean())/A.scale))
                    seen.add((i,last));count+=1
                if last is None or i%period==0 or age>=A.H:last=i
        rows.append(dict(stream=k,origins=A.n,examples=count,last_target_available=int(A.orig[-1]+A.H),first_B=first_B))
        assert rows[-1]['last_target_available']<=first_B
    X=np.stack(X);Y=np.array(Y);mu=X.mean(0);sd=X.std(0)+1e-8;mu[0]=0.;sd[0]=1.
    Z=(X-mu)/sd;w=np.linalg.solve(Z.T@Z+np.eye(4),Z.T@Y)
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=w.tolist(),reference_mase_A=float(np.mean(refm)),examples=len(Y),roles=rows,
        reference_max_abs=maxdiff,seconds=time.time()-start,feature_dim=4,ridge_penalty=1.,initial_covariance='identity',forgetting=.995)

def cases_for(old,tail,fit):
    spec=old['methods']['reference']['ref'];cases={}
    for name in ['reference','persistence','seasonal','small','full']:
        v=old['methods'][name];cases[name]=dict(kind='static',ref=v['ref'],cal=v['cal'])
    for period in PERIODS:
        cases[f'periodic_{period}']=dict(kind='periodic',ref=spec,cal=tail if period==tail['period'] else None,period=period)
    for p in RATES:
        for j,eps in enumerate(EPS):
            cases[f'adaptive_p{p:g}_e{j}']=dict(kind='adaptive',ref=spec,cal=None,policy=dict(p=p,epsilon=None if eps is None else eps*fit['reference_mase_A'],multiplier=eps))
    assert len(cases)==40
    return cases

def score_calibration(e,streams,preds,fixed=None):
    options=[(fixed['qscale'],fixed['gscale'])] if fixed is not None else [(q,g) for q in [1.,1.25,1.5] for g in [.5,1.,2.]]
    rows=[]
    for q,g in options:
        ms=[]
        for S,pred in zip(streams,preds):
            half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*q,gamma=e.old.sel['qt_gamma']*g),e.U)['half'];ms.append(V.metrics(S,pred,half))
        rows.append(dict(qscale=q,gscale=g,**{key:float(np.mean([m[key] for m in ms])) for key in ms[0]}))
    feasible=[r for r in rows if r['coverage']>=.88]
    return min(feasible or rows,key=lambda r:r['iscore'])

def develop(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);p=G.stem(a,OUT).with_name(G.stem(a,OUT).name+'_selection.json')
    if p.exists():print('Preserving',p,flush=True);return
    checks=json.loads((OUT/'preflight.json').read_text());assert checks['source_sha256']==G.sha(__file__)
    assert checks['protocol_sha256']==G.sha(PLAN)
    oldfile=G.stem(a,V.OUT).with_suffix('.json');old=json.loads(oldfile.read_text());assert old['source_sha256']==G.sha(V.__file__)
    tailfile=G.stem(a,T.OUT).with_suffix('.json');td=json.loads(tailfile.read_text());tail=td['chosen'];prior=R.dest(a)
    assert old['screen_sha256']==G.sha(tailfile) and td['prior_selection_sha256']==G.sha(prior)
    inputs=dict(td['input_sha256']);inputs.update({str(f):G.sha(f) for f in [oldfile,tailfile,prior,Path(V.__file__),Path(__file__),PLAN,OUT/'preflight.json',Path(ops.__file__)]})
    for name,digest in inputs.items():assert G.sha(name)==digest
    start=time.time();e=R.Engine(a,json.loads(prior.read_text())['metadata']);full=e.streams('val')
    arrays={};metrics={};diagnostics={};timings=[];errors=[]
    with torch.inference_mode():
        fit=warm_start(a,e,full,tail,old['methods']['reference']['ref']);streams=[R.sub(s,s.n//2,s.n) for s in full];cases=cases_for(old,tail,fit)
        previous=np.load(oldfile.with_suffix('.npz'))
        for name,case in cases.items():
            preds=[];diags=[]
            for k,S in enumerate(streams):
                pred,_,_,controller=execute(S,e,case,tail,fit,seed_for(a,k,0));preds.append(pred)
                previous_name='reuse' if name==f"periodic_{tail['period']}" else name
                if previous_name in old['methods']:assert np.array_equal(pred,previous[f'{previous_name}|stream{k}|pred'])
                if controller is not None:diags.append(dict(stream=k,queries=controller.queries,audits=controller.audits,updates=controller.updates,pending=len(controller.pending),max_pending=controller.max_pending))
            m=score_calibration(e,streams,preds,case['cal']);case['cal']=dict(qscale=m['qscale'],gscale=m['gscale']);metrics[name]=m;diagnostics[name]=diags
            for k,pred in enumerate(preds):arrays[f'{name}|stream{k}|pred']=pred
        rng=np.random.default_rng(93017)
        for k,S in enumerate(streams):
            for rep in range(3):
                for order,name in enumerate(rng.permutation(list(cases))):
                    case=cases[name];pred,half,elapsed,control=execute(S,e,case,tail,fit,seed_for(a,k,0))
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred'])
                    if rep==0:
                        offline=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*case['cal']['qscale'],gamma=e.old.sel['qt_gamma']*case['cal']['gscale']),e.U)['half']
                        err=float(np.max(np.abs(half-offline)));assert err<1e-10
                        errors.append(dict(method=name,stream=k,qt_max_abs=err));arrays[f'{name}|stream{k}|half']=half
                    else:assert np.array_equal(half,arrays[f'{name}|stream{k}|half'])
                    timings.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
        frame=pd.DataFrame(timings)
        for name,m in metrics.items():
            m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean())
            m['violation']=max(G.compare(m,td['full_reference']),G.compare(m,metrics['reference']));m['feasible']=m['violation']<=1e-12
        def select(names):
            good=[n for n in names if metrics[n]['feasible']]
            choice=min(good,key=lambda n:(metrics[n]['c_total'],metrics[n]['mase'],n)) if good else min(names,key=lambda n:(metrics[n]['violation'],metrics[n]['c_total'],n))
            return dict(name=choice,feasible=bool(good),case=cases[choice],metrics=metrics[choice])
        selected={f'p{p:g}':select([n for n,c in cases.items() if c['kind']=='adaptive' and c['policy']['p']==p]) for p in RATES}
        selected['periodic']=select([n for n,c in cases.items() if c['kind']=='periodic'])
        selected['nonreuse']=select([n for n,c in cases.items() if c['kind']=='static'])
    frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),selected=selected,cases=cases,metrics=metrics,diagnostics=diagnostics,qt_checks=errors,fit=fit,tail=tail,
        full_reference=td['full_reference'],seconds=time.time()-start,source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),input_sha256=inputs,
        output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        environment=dict(platform=platform.platform(),torch=torch.__version__,threads=torch.get_num_threads(),load_average=os.getloadavg()),
        scope='Repeated-development selection with fully measured computation; every test and independent selection audit remains pending')
    p.write_text(json.dumps(result,indent=2)+'\n');p.with_suffix('.sha256').write_text(G.sha(p)+'\n')
    print('DEVELOP',a.dataset,a.horizon,a.seed,round(time.time()-start,1),{k:(v['name'],v['feasible'],round(v['metrics']['c_total'],2)) for k,v in selected.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);develop(p.parse_args())
