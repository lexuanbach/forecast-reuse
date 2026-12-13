"""Validation-only causal reuse headroom screen; omitted overhead is explicit."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sim
import historical_reference as R
import historical_guard as G
from historical_cheaproutes import seasonal
OUT=G.ROOT/'historical_reuse_screen'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_screen.md'

def reuse(orig,X,H,season,query,period,correction):
    """query(i) is called only when its prediction is executed and cached."""
    assert period in [1,2,4,8,16] and correction in [0.,.5,1.]
    n=len(orig);pred=np.empty((n,H));fresh=np.zeros(n,bool);source=np.empty(n,int)
    last=None;cached=None
    for i,t in enumerate(orig):
        age=H if last is None else int(t-orig[last])
        if last is None or i%period==0 or age>=H:
            cached=np.asarray(query(i),dtype=float).copy();assert cached.shape==(H,)
            last=i;pred[i]=cached;fresh[i]=True
        else:
            assert 0<age<H
            keep=H-age
            pred[i,:keep]=cached[age:]
            if correction:pred[i,:keep]+=correction*(X[i,-1]-cached[age-1])
            pred[i,keep:]=seasonal(X[i],H,season)[keep:]
        source[i]=last
    return pred,fresh,source

def check():
    OUT.mkdir(exist_ok=True);rows=[]
    for stride in [1,2,4]:
        for H in [24,96]:
            orig=np.arange(340,420,stride);X=np.stack([np.arange(t-336,t,dtype=float) for t in orig])
            reference=orig[:,None]+np.arange(H)[None,:];seen=[]
            for period in [1,2,4,8,16]:
                for correction in [0.,.5,1.]:
                    seen.clear()
                    def query(i):seen.append(i);return reference[i]
                    pred,fresh,source=reuse(orig,X,H,24,query,period,correction)
                    assert seen==np.flatnonzero(fresh).tolist()
                    for i in range(len(orig)):
                        age=int(orig[i]-orig[source[i]])
                        if fresh[i]:assert np.array_equal(pred[i],reference[i])
                        else:
                            assert age<H
                            for h in range(H-age):assert pred[i,h]==orig[i]+h
                            assert np.array_equal(pred[i,H-age:],seasonal(X[i],H,24)[H-age:])
                    if period==1:assert np.array_equal(pred,reference)
                    biased=reference+3.
                    corrected,flags,sources=reuse(orig,X,H,24,lambda i:biased[i],period,correction)
                    for i in range(len(orig)):
                        age=int(orig[i]-orig[sources[i]])
                        if flags[i]:assert np.array_equal(corrected[i],biased[i])
                        else:
                            expected=orig[i]+np.arange(H-age)+3*(1-correction)
                            assert np.array_equal(corrected[i,:H-age],expected)
                            assert np.array_equal(corrected[i,H-age:],seasonal(X[i],H,24)[H-age:])
                    altered=reference.astype(float).copy();altered[~fresh]=1e12
                    other,flags,sources=reuse(orig,X,H,24,lambda i:altered[i],period,correction)
                    assert np.array_equal(pred,other) and np.array_equal(flags,fresh)
                    # Perturb all contexts and query predictions after a cutoff: prefix cannot change.
                    cut=len(orig)//2;xx=X.copy();rr=reference.astype(float).copy();xx[cut:]=-1e12;rr[cut:]=1e12
                    other,_,_=reuse(orig,xx,H,24,lambda i:rr[i],period,correction)
                    assert np.array_equal(pred[:cut],other[:cut])
                    rows.append(dict(stride=stride,H=H,period=period,correction=correction,passed=True))
    result=dict(cases=len(rows),checks=rows,source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),
        scope='Analytical target alignment, query-access and causal-prefix checks; reuse takes no future-target argument')
    (OUT/'checks.json').write_text(json.dumps(result,indent=2)+'\n');print('Passed',len(rows),'causal reuse cases')

def run(a):
    torch.set_num_threads(1);start=time.time();OUT.mkdir(exist_ok=True)
    p=G.stem(a,OUT).with_suffix('.json')
    if p.exists():print('Preserving',p,flush=True);return
    checks=json.loads((OUT/'checks.json').read_text());assert checks['source_sha256']==G.sha(__file__)
    assert checks['protocol_sha256']==G.sha(PLAN)
    prior=R.dest(a);saved=json.loads(prior.read_text());assert G.sha(prior)==prior.with_suffix('.sha256').read_text().strip()
    e=R.Engine(a,saved['metadata']);streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')]
    baseline=saved['metadata']['original_comparator'];ref=baseline['reference']
    refs=[e.reference_out(s,ref) for s in streams]
    reproduced=e.score(streams,refs,ref['spec']);err=max(abs(reproduced[k]-baseline[k]) for k in G.KEYS)
    assert err<1e-8,(a,err)
    candidates=[];arrays={};configurations=[(1,0.)]+[(k,g) for k in [2,4,8,16] for g in [0.,.5,1.]]
    for period,gain in configurations:
        outputs=[];rates=[];ages=[]
        for k,(S,base) in enumerate(zip(streams,refs)):
            pred,fresh,source=reuse(S.orig,S.X,S.H,S.season,lambda i:base['yhat'][i],period,gain)
            if period==1:assert np.array_equal(pred,base['yhat'])
            out=sim.empty_out(S.n,S.H,len(e.old.R));out['yhat']=pred
            # Complete reference path on refresh, scale only on reuse; missing work is deliberately waived.
            out['c_inf']=np.where(fresh,base['c_inf'],e.old.U['scale']);out['lat']=out['c_inf'].copy()
            outputs.append(out);rates.append(float(fresh.mean()));ages.append(int((S.orig-S.orig[source]).max()))
            tag=f'k{period}_g{gain:g}_stream{k}'
            arrays[tag+'|pred']=pred;arrays[tag+'|refresh']=fresh;arrays[tag+'|source']=source
            arrays[f'stream{k}|origins']=S.orig
        m=e.score(streams,outputs)
        violation=max(G.compare(m,e.old.prior['full_reference']),G.compare(m,baseline))
        candidates.append(dict(period=period,correction=gain,feasible=violation<=1e-12,violation=violation,
            refresh_rate=float(np.mean(rates)),max_raw_age=max(ages),
            overhead_budget_us=.85*baseline['c_total']-m['c_total'],**m))
        print(a.dataset,a.horizon,a.seed,period,gain,'feasible',violation<=1e-12,'headroom',round(candidates[-1]['overhead_budget_us'],3),flush=True)
    feasible=[r for r in candidates if r['feasible']]
    chosen=min(feasible,key=lambda r:(r['c_total'],r['mase'])) if feasible else min(candidates,key=lambda r:(r['violation'],r['c_total']))
    pd.DataFrame(candidates).to_csv(p.with_suffix('.csv'),index=False)
    np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),candidates=candidates,chosen=chosen,original_comparator=baseline,
        full_reference=e.old.prior['full_reference'],reference_replay_max_error=err,seconds=time.time()-start,
        source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),prior_selection_sha256=G.sha(prior),
        input_sha256={str(f):G.sha(f) for f in [Path(__file__).with_name('historical_reference.py'),Path(__file__).with_name('sim.py'),OUT/'checks.json']},
        output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        scope='Validation-only screen with explicitly omitted reuse/routing/audit overhead; not a full-cost or test pass')
    p.write_text(json.dumps(result,indent=2)+'\n');print('DONE',a.dataset,a.horizon,a.seed,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.dataset=='check':check()
    else:assert a.dataset in ['ETTh1','ETTm1','Electricity','Weather'] and a.horizon in [24,96] and a.seed in [0,1,2];run(a)
