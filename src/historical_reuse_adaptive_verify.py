"""Independent real-data fit, prediction, feedback, cost and selection checks."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import historical_reuse_adaptive as A
import historical_reuse_adaptive_checks as C
import historical_reuse_runtime as V
import historical_reference as R
import historical_guard as G

OUT=G.ROOT/'historical_reuse_adaptive_verify'

def manual_candidate(x,cache,age,H,season,tail):
    shift=tail['correction']*(x[-1]-cache[age-1]);m=min(season,len(x));pred=[]
    for h in range(H):
        if h<H-age:v=cache[h+age]+shift
        elif tail['tail']=='seasonal':v=x[-m+h%m]
        elif tail['tail']=='hold':v=cache[-1]+shift
        else:v=cache[-1]+shift+x[-m+h%m]-x[-m+(H-age-1)%m]
        pred.append(v)
    return np.array(pred)

def verify(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);out=G.stem(a,OUT).with_suffix('.json')
    if out.exists():print('Preserving',out,flush=True);return
    p=G.stem(a,A.OUT).with_name(G.stem(a,A.OUT).name+'_selection.json');d=json.loads(p.read_text())
    assert G.sha(p)==p.with_suffix('.sha256').read_text().strip()
    assert d['source_sha256']==G.sha(A.__file__) and d['protocol_sha256']==G.sha(A.PLAN)
    for name,digest in d['input_sha256'].items():assert G.sha(name)==digest
    for name,digest in d['output_sha256'].items():assert G.sha(p.parent/name)==digest
    e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);full=e.streams('val');tail=d['tail'];fit=d['fit']
    refspec=d['cases']['reference']['ref'];X=[];Y=[];roles=[];reference_mases=[]
    arrays=np.load(p.with_suffix('.npz'));timing=pd.read_csv(p.with_suffix('.csv'));all_metrics={};replays=[];max_w=0.;max_metric=0.
    with torch.inference_mode():
        for k,S in enumerate(full):
            mid=S.n//2;B=R.sub(S,mid,S.n);end=sum(int(t)+S.H<=int(B.orig[0]) for t in S.orig);train=R.sub(S,0,end)
            ref=V.Reference(e,train,refspec);refpred=np.stack([ref(x,t) for x,t in zip(train.X,train.orig)])
            reference_mases.append(float(np.abs(refpred-train.Y).mean()/train.scale));seen=set();count=0
            for cadence in [1,2,4,8,16,32,64]:
                source=-1
                for i,t in enumerate(train.orig):
                    age=train.H if source<0 else int(t-train.orig[source])
                    if source>=0 and 0<age<train.H and (i,source) not in seen:
                        prop=manual_candidate(train.X[i],refpred[source],age,train.H,train.season,tail)
                        innovation=(train.X[i,-1]-refpred[source,age-1])/train.scale
                        X.append([1.,age/train.H,innovation,abs(innovation)])
                        Y.append(float(np.sum(np.abs(prop-train.Y[i])-np.abs(refpred[i]-train.Y[i]))/(train.H*train.scale)))
                        seen.add((i,source));count+=1
                    if source<0 or i%cadence==0 or age>=train.H:source=i
            roles.append(dict(stream=k,origins=train.n,examples=count,last_target_available=int(train.orig[-1]+train.H),first_B=int(B.orig[0])))
        X=np.array(X);Y=np.array(Y);mu=np.mean(X,axis=0);sd=np.std(X,axis=0)+1e-8;mu[0]=0.;sd[0]=1.;Z=(X-mu)/sd
        # Independent augmented least-squares formulation of ridge, not the producer's normal equations.
        w=np.linalg.lstsq(np.vstack([Z,np.eye(4)]),np.r_[Y,np.zeros(4)],rcond=None)[0]
        max_w=float(np.max(np.abs(w-np.array(fit['w']))));assert max_w<1e-9
        assert roles==fit['roles'] and len(Y)==fit['examples']
        assert np.max(np.abs(mu-fit['mu']))<1e-12 and np.max(np.abs(sd-fit['sd']))<1e-12
        assert abs(np.mean(reference_mases)-fit['reference_mase_A'])<1e-12
        streams=[R.sub(s,s.n//2,s.n) for s in full]
        for name,case in d['cases'].items():
            measurements=[]
            for k,S in enumerate(streams):
                pred=arrays[f'{name}|stream{k}|pred'];half=arrays[f'{name}|stream{k}|half'];lo=pred-half;hi=pred+half
                score=(hi-lo)+20*np.maximum(lo-S.Y,0)+20*np.maximum(S.Y-hi,0)
                measurements.append(dict(mase=float(np.mean(np.abs(S.Y-pred)/S.scale)),iscore=float(np.mean(score/S.scale)),coverage=float(np.mean((S.Y>=lo)&(S.Y<=hi)))))
            m={key:float(np.mean([z[key] for z in measurements])) for key in measurements[0]}
            err=max(abs(m[key]-d['metrics'][name][key]) for key in m);max_metric=max(max_metric,err);assert err<1e-10
            raw=timing[timing.method==name];assert (raw.groupby('stream').size()==3).all()
            m['c_total']=float(raw.groupby('stream').us_per_origin.median().mean());assert abs(m['c_total']-d['metrics'][name]['c_total'])<1e-10
            m['violation']=max(G.compare(m,d['full_reference']),G.compare(m,d['metrics']['reference']));m['feasible']=m['violation']<=1e-12
            assert m['feasible']==d['metrics'][name]['feasible'] and abs(m['violation']-d['metrics'][name]['violation'])<1e-10
            all_metrics[name]=m
        for family,selected in d['selected'].items():
            if family=='nonreuse':names=[n for n,c in d['cases'].items() if c['kind']=='static']
            elif family=='periodic':names=[n for n,c in d['cases'].items() if c['kind']=='periodic']
            else:names=[n for n,c in d['cases'].items() if c['kind']=='adaptive' and c['policy']['p']==float(family[1:])]
            good=[n for n in names if all_metrics[n]['feasible']]
            best=min(good,key=lambda n:(all_metrics[n]['c_total'],all_metrics[n]['mase'],n)) if good else min(names,key=lambda n:(all_metrics[n]['violation'],all_metrics[n]['c_total'],n))
            assert best==selected['name'] and bool(good)==selected['feasible']
            name=selected['name'];case=selected['case']
            for k,S in enumerate(streams):
                ref=V.Reference(e,S,case['ref']);refs=np.stack([ref(x,t) for x,t in zip(S.X,S.orig)])
                if case['kind']=='adaptive':
                    seed=A.seed_for(a,k,0);coins=np.random.default_rng(seed).random(S.n)
                    expected=C.oracle(S.orig,S.X,S.Y,refs,S.H,S.season,S.scale,tail,fit,case['policy'],coins)
                    assert np.max(np.abs(expected['pred']-arrays[f'{name}|stream{k}|pred']))<1e-10
                    lookup={int(t):i for i,t in enumerate(S.orig)};seen=[]
                    def query(x,t):i=lookup[int(t)];seen.append(i);return refs[i].copy()
                    pred,half,_,control=A.execute(S,e,case,tail,fit,seed,trace=True,reference_callback=query)
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']) and np.array_equal(half,arrays[f'{name}|stream{k}|half'])
                    assert seen==expected['queries']
                    updates=[v for v in control.events if v['kind']=='update'];decisions=[v for v in control.events if v['kind']=='decision']
                    assert len(updates)==len(expected['updates']) and len(control.pending)==expected['pending']
                    for u,v in zip(updates,expected['updates']):
                        assert (u['i'],u['index'])==(v['i'],v['index']) and decisions[u['index']]['audited'] and u['origin']+S.H<=u['t']
                        assert abs(u['gap']-v['gap'])<1e-10 and np.max(np.abs(np.array(u['w_after'])-v['w']))<1e-9
                        assert np.max(np.abs(np.array(u['P_after'])-v['P']))<1e-9
                    for u,v in zip(decisions,expected['decisions']):
                        assert u['reuse']==v['reuse'] and u['audited']==v['audit'] and u['cache_source']==v['source']
                        if u['reuse'] and u['audited']:assert u['source']==u['cache_source']
                    (OUT/f'{p.stem}_{family}_stream{k}_events.json').write_text(json.dumps(control.events)+'\n')
                    replays.append(dict(family=family,stream=k,queries=control.queries,updates=control.updates,audits=control.audits,pending=len(control.pending)))
                elif case['kind']=='periodic':
                    last=-1;pred=np.empty_like(refs)
                    for i,t in enumerate(S.orig):
                        age=S.H if last<0 else int(t-S.orig[last])
                        if last<0 or i%case['period']==0 or age>=S.H:last=i;pred[i]=refs[i]
                        else:pred[i]=manual_candidate(S.X[i],refs[last],age,S.H,S.season,tail)
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred'])
                else:assert np.array_equal(refs,arrays[f'{name}|stream{k}|pred'])
    result=dict(args=vars(a),selection_sha256=G.sha(p),source_sha256=G.sha(__file__),oracle_sha256=G.sha(C.__file__),fit_max_abs=max_w,
        candidate_metrics_checked=len(all_metrics),max_metric_error=max_metric,selected_families_checked=len(d['selected']),replays=replays,passed=True,
        scope='Independent real validation fit/role, metric/cost/selection and selected causal trajectory replay. No test data constructed.')
    out.write_text(json.dumps(result,indent=2)+'\n');print('VERIFIED',a.dataset,a.horizon,a.seed,'ridge max',max_w,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);verify(p.parse_args())
