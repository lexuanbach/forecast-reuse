"""Age-bounded paid refresh; all development checks precede retained-test use."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,copy,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sim
import historical_guard as G
import historical_reference as R
import historical_reuse_runtime as V
import historical_reuse_adaptive as A

OUT=G.ROOT/'historical_reuse_bounded';PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_bounded.md'
CAPS=[1,2,4,8,16]
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def path(a):return G.stem(a,OUT).with_name(G.stem(a,OUT).name+'_selection.json')
def prior(a):return G.stem(a,A.OUT).with_name(G.stem(a,A.OUT).name+'_selection.json')

class Bounded(A.Controller):
    def __init__(self,*args,cap_raw=None,**kwargs):super().__init__(*args,**kwargs);self.cap_raw=cap_raw;self.forced=0
    def __call__(self,x,t):
        force=self.cap_raw is not None and self.origin is not None and t-self.origin>=self.cap_raw
        if force:self.forced+=1
        previous=self.spec
        if force:self.spec=dict(previous,epsilon=-float('inf'))
        try:pred=super().__call__(x,t)
        finally:self.spec=previous
        if self.trace:self.events[-1]['cap_forced']=bool(force)
        return pred

class AgePeriodic:
    def __init__(self,H,season,query,tail,cap_raw):
        self.H=H;self.season=season;self.query=query;self.tail=tail;self.cap_raw=cap_raw;self.cache=None;self.origin=None;self.queries=0;self.updates=0;self.audits=0;self.last_choice=1;self.last_audited=False
    def __call__(self,x,t):
        age=self.H if self.origin is None else int(t-self.origin)
        fresh=self.cache is None or age>=min(self.cap_raw,self.H)
        if fresh:self.cache=self.query(x,t).copy();self.origin=int(t);self.queries+=1
        pred=self.cache.copy() if fresh else A.proposal(x,self.cache,age,self.H,self.season,self.tail)
        self.last_choice=int(fresh);return pred

def execute(S,e,case,tail,fit,rngseed,trace=False,reference_callback=None):
    if case['kind'] not in ['bounded','age_periodic']:return A.execute(S,e,case,tail,fit,rngseed,trace,reference_callback)
    query=reference_callback if reference_callback is not None else V.Reference(e,S,case['ref'])
    if case['kind']=='bounded':control=Bounded(S.H,S.season,S.scale,query,tail,fit,case['policy'],rngseed,trace,cap_raw=case['cap']*S.stride)
    else:control=AgePeriodic(S.H,S.season,query,tail,case['cap']*S.stride)
    cal=case['cal'] or dict(qscale=1.,gscale=1.);online=V.Online(S.H,S.stride,S.season,e.old.arr['q0']*cal['qscale'],e.old.sel['qt_gamma']*cal['gscale'],control)
    pred=np.empty((S.n,S.H));half=np.empty_like(pred);start=time.perf_counter_ns()
    for i,t in enumerate(S.orig):pred[i],half[i]=online.step(S.X[i],t)
    elapsed=(time.perf_counter_ns()-start)/1000
    return pred,half,elapsed,control

def blocks(S):
    edges=np.linspace(0,S.n,4,dtype=int);result=[]
    for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        boundary=int(S.orig[hi]) if hi<S.n else int(S.orig[-1]+S.stride)
        idx=np.arange(lo,hi);idx=idx[S.orig[idx]+S.H<=boundary];assert len(idx)>0
        result.append(dict(block=j,lo=int(lo),hi=int(hi),boundary=boundary,indices=idx.tolist(),n=len(idx),omitted=int(hi-lo-len(idx)),last_target=int(S.orig[idx[-1]]+S.H)))
    return result

def score(S,pred,half,idx=None):
    idx=slice(None) if idx is None else np.array(idx,dtype=int)
    error=np.abs(S.Y[idx]-pred[idx]);width=half[idx];return dict(mase=float(error.mean()/S.scale),iscore=float((2*width+20*np.maximum(error-width,0)).mean()/S.scale),coverage=float((error<=width).mean()))
def mean_scores(rows):return {k:float(np.mean([r[k] for r in rows])) for k in ['mase','iscore','coverage']}
def calibration(e,streams,preds,bounds,fixed=None):
    choices=[(fixed['qscale'],fixed['gscale'])] if fixed else [(q,g) for q in [1.,1.25,1.5] for g in [.5,1.,2.]];rows=[]
    for q,g in choices:
        metrics=[]
        for S,pred,bb in zip(streams,preds,bounds):
            half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*q,gamma=e.old.sel['qt_gamma']*g),e.U)['half'];metrics.append(score(S,pred,half,bb[0]['indices']))
        rows.append(dict(qscale=q,gscale=g,**mean_scores(metrics)))
    good=[r for r in rows if r['coverage']>=.88];chosen=min(good or rows,key=lambda r:r['iscore'])
    return dict(qscale=chosen['qscale'],gscale=chosen['gscale']),rows

def make_cases(d):
    cases=copy.deepcopy(d['cases'])
    for name,case in cases.items():
        if case['kind']!='static':case['cal']=None
    for cap in CAPS:
        for p in [0.,.05]:
            for j,eps in enumerate(A.EPS):
                cases[f'bounded_c{cap}_p{p:g}_e{j}']=dict(kind='bounded',ref=d['cases']['reference']['ref'],cal=None,cap=cap,policy=dict(p=p,epsilon=None if eps is None else eps*d['fit']['reference_mase_A'],multiplier=eps))
        cases[f'age_periodic_{cap}']=dict(kind='age_periodic',ref=d['cases']['reference']['ref'],cal=None,cap=cap)
    assert len(cases)==115;return cases

def choose(cases,metrics):
    families={f'p{p:g}':[n for n,c in cases.items() if c['kind'] in ['adaptive','bounded'] and c['policy']['p']==p] for p in [0.,.05]}
    families['unbounded_p0.05']=[n for n,c in cases.items() if c['kind']=='adaptive' and c['policy']['p']==.05]
    families['periodic']=[n for n,c in cases.items() if c['kind'] in ['periodic','age_periodic']]
    families['nonreuse']=[n for n,c in cases.items() if c['kind']=='static'];selected={}
    for family,names in families.items():
        good=[n for n in names if metrics[n]['feasible']]
        pick=min(good,key=lambda n:(metrics[n]['c_total'],metrics[n]['mase'],n)) if good else min(names,key=lambda n:(metrics[n]['violation'],metrics[n]['c_total'],n))
        selected[family]=dict(name=pick,feasible=bool(good),case=cases[pick],metrics=metrics[pick])
    return selected

def develop(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);OUT.mkdir(exist_ok=True);p=path(a)
    if p.exists():print('Preserving',p,flush=True);return
    pre=json.loads((OUT/'preflight.json').read_text());assert pre['source_sha256']==G.sha(__file__) and pre['protocol_sha256']==G.sha(PLAN)
    old=prior(a);d=json.loads(old.read_text());assert d['source_sha256']==G.sha(A.__file__) and G.sha(old)==old.with_suffix('.sha256').read_text().strip()
    for name,h in d['input_sha256'].items():assert G.sha(name)==h
    assert G.sha(old.with_suffix('.npz'))==d['output_sha256'][old.with_suffix('.npz').name]
    e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')];bounds=[blocks(S) for S in streams];cases=make_cases(d);previous=np.load(old.with_suffix('.npz'))
    arrays={};hashes={};metrics={};blockmetrics={};calibration_rows={};timings=[];checks=[];diagnostics={};start=time.time()
    with torch.inference_mode():
        for name,case in cases.items():
            preds=[];diag=[]
            for k,S in enumerate(streams):
                pred,_,_,control=execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,0));preds.append(pred)
                if name in d['cases']:assert np.array_equal(pred,previous[f'{name}|stream{k}|pred'])
                if control is not None:diag.append(dict(stream=k,queries=control.queries,audits=control.audits,updates=control.updates,cap_forced=getattr(control,'forced',None)))
            cal,options=calibration(e,streams,preds,bounds,case['cal']);case['cal']=cal;calibration_rows[name]=options;mm=[];bm=[[] for _ in range(3)]
            for k,(S,pred,bb) in enumerate(zip(streams,preds,bounds)):
                half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*cal['qscale'],gamma=e.old.sel['qt_gamma']*cal['gscale']),e.U)['half'];mm.append(score(S,pred,half))
                for j,b in enumerate(bb):bm[j].append(score(S,pred,half,b['indices']))
                arrays[f'{name}|stream{k}|pred']=pred;arrays[f'{name}|stream{k}|half']=half
                hashes[f'{name}|stream{k}']=dict(pred=digest(pred),half=digest(half))
            metrics[name]=mean_scores(mm);blockmetrics[name]=[mean_scores(z) for z in bm];diagnostics[name]=diag
        rng=np.random.default_rng(94117)
        for k,S in enumerate(streams):
            for rep in range(3):
                for order,name in enumerate(rng.permutation(list(cases))):
                    pred,half,elapsed,control=execute(S,e,cases[name],d['tail'],d['fit'],A.seed_for(a,k,0))
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']);err=float(np.max(np.abs(half-arrays[f'{name}|stream{k}|half'])));assert err<1e-10
                    timings.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
                    if rep==0:checks.append(dict(method=name,stream=k,qt_max_abs=err))
        frame=pd.DataFrame(timings)
        for name,m in metrics.items():
            m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean())
            fullguard=max(G.compare(m,d['full_reference']),G.compare(m,metrics['reference']))
            blockguard=max(G.compare(b,r) for b,r in zip(blockmetrics[name],blockmetrics['reference']))
            m.update(whole_violation=fullguard,block_violation=blockguard,violation=max(fullguard,blockguard),feasible=max(fullguard,blockguard)<=1e-12)
        selected=choose(cases,metrics)
    # Full candidate outputs have hashes; only selected arrays and fixed controls need another stored copy.
    keep={s['name'] for s in selected.values()}|{n for n,c in cases.items() if c['kind']=='static'}
    saved={k:v for k,v in arrays.items() if k.split('|')[0] in keep}
    frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**saved)
    inputs={str(x):G.sha(x) for x in [old,old.with_suffix('.npz'),R.dest(a),PLAN,OUT/'preflight.json',Path(A.__file__),Path(V.__file__),Path(R.__file__),Path(G.__file__)]}
    result=dict(args=vars(a),candidates=115,selected=selected,cases=cases,metrics=metrics,block_metrics=blockmetrics,calibration_options=calibration_rows,boundaries=bounds,output_hashes=hashes,diagnostics=diagnostics,qt_checks=checks,fit=d['fit'],tail=d['tail'],full_reference=d['full_reference'],source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),input_sha256=inputs,output_sha256={p.with_suffix(x).name:G.sha(p.with_suffix(x)) for x in ['.csv','.npz']},seconds=time.time()-start,environment=dict(platform=platform.platform(),threads=torch.get_num_threads(),load_average=os.getloadavg()),scope='Development-only age-cap and temporal selection; original tests/gates untouched')
    p.write_text(json.dumps(result,indent=2)+'\n');p.with_suffix('.sha256').write_text(G.sha(p)+'\n');print('DEVELOP',a.dataset,a.horizon,a.seed,round(result['seconds'],1),{k:(v['name'],v['feasible']) for k,v in selected.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);develop(p.parse_args())
