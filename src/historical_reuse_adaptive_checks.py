"""Independent causal trajectory oracle for paid adaptive refresh."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json
import numpy as np
import historical_reuse_adaptive as A
import historical_guard as G

def oracle(orig,X,Y,refs,H,season,scale,tail,fit,spec,coins):
    w=np.array(fit['w']);P=np.eye(4);mu=np.array(fit['mu']);sd=np.array(fit['sd'])
    cache=None;last=-1;pending=[];updates=[];queries=[];predictions=[];decisions=[]
    for i,t in enumerate(orig):
        due=[j for j in pending if orig[j[0]]+H<=t]
        pending=[j for j in pending if orig[j[0]]+H>t]
        for j,phi,proposal,reference in due:
            age=int(t-orig[j]);truth=X[i,-age:None if age==H else H-age]
            assert np.array_equal(truth,Y[j])
            gap=float(np.sum(np.abs(proposal-truth)-np.abs(reference-truth))/(H*scale))
            Px=P@phi;k=Px/(.995+phi@Px);w=w+k*(gap-phi@w);P=(P-np.outer(k,Px))/.995
            updates.append(dict(i=i,index=j,gap=gap,w=w.copy(),P=P.copy()))
        age=H if last<0 else int(t-orig[last]);eligible=last>=0 and 0<age<H;candidate=None;phi=None
        if eligible:
            delta=tail['correction']*(X[i,-1]-cache[age-1]);candidate=np.empty(H);m=min(season,len(X[i]))
            for h in range(H):
                if h<H-age:candidate[h]=cache[h+age]+delta
                elif tail['tail']=='seasonal':candidate[h]=X[i,-m+h%m]
                elif tail['tail']=='hold':candidate[h]=cache[-1]+delta
                else:candidate[h]=cache[-1]+delta+X[i,-m+h%m]-X[i,-m+(H-age-1)%m]
            innovation=(X[i,-1]-cache[age-1])/scale
            phi=(np.array([1.,age/H,innovation,abs(innovation)])-mu)/sd
            reuse=spec['epsilon'] is None or float(phi@w)<=spec['epsilon']
        else:reuse=False
        audit=eligible and coins[i]<spec['p']
        if not reuse or audit:queries.append(i)
        if reuse:predictions.append(candidate.copy())
        else:cache=refs[i].copy();last=i;predictions.append(cache.copy())
        if audit:pending.append((i,phi.copy(),candidate.copy(),refs[i].copy()))
        decisions.append(dict(reuse=bool(reuse),audit=bool(audit),source=int(orig[last]),pending=len(pending)))
    return dict(pred=np.stack(predictions),updates=updates,queries=queries,decisions=decisions,pending=len(pending))

def check():
    rows=[];audit_reuse=0;shared=0;max_error=0.
    for stride in [1,2,4]:
        for H in [24,96]:
            orig=np.arange(340,700,stride);grid=np.arange(900,dtype=float)
            for mode in ['linear','oscillating']:
                y=grid*.01 if mode=='linear' else np.sin(grid*.07)+.15*np.cos(grid*.17)
                X=np.stack([y[t-336:t] for t in orig]);Y=np.stack([y[t:t+H] for t in orig])
                refs=Y+.1*np.sin(orig[:,None]*.03)+.05
                for tailname in ['hold','seasonal','anchored']:
                    tail=dict(tail=tailname,correction=.5);fit=dict(mu=[0.,.2,0.,.2],sd=[1.,.3,.5,.5],w=[.02,.03,-.03,.1])
                    for p in A.RATES:
                        for epsilon in [.01,None]:
                            spec=dict(p=p,epsilon=epsilon);seed=[9401,stride,H];coins=np.random.default_rng(seed).random(len(orig));seen=[]
                            lookup={int(t):i for i,t in enumerate(orig)}
                            def query(x,t):i=lookup[int(t)];seen.append(i);return refs[i].copy()
                            c=A.Controller(H,24,1.,query,tail,fit,spec,seed,trace=True)
                            actual=np.stack([c(x,t) for x,t in zip(X,orig)])
                            expected=oracle(orig,X,Y,refs,H,24,1.,tail,fit,spec,coins)
                            err=float(np.max(np.abs(actual-expected['pred'])));max_error=max(max_error,err);assert err<1e-10
                            assert seen==expected['queries'] and len(c.pending)==expected['pending']
                            updates=[e for e in c.events if e['kind']=='update'];decisions=[e for e in c.events if e['kind']=='decision']
                            assert len(updates)==len(expected['updates'])==c.updates
                            for u,v in zip(updates,expected['updates']):
                                assert (u['i'],u['index'])==(v['i'],v['index']) and orig[v['index']]+H<=u['t']
                                assert abs(u['gap']-v['gap'])<1e-12 and np.max(np.abs(np.array(u['w_after'])-v['w']))<1e-10
                                assert np.max(np.abs(np.array(u['P_after'])-v['P']))<1e-10
                                assert decisions[u['index']]['audited']
                            for d,v in zip(decisions,expected['decisions']):
                                assert d['reuse']==v['reuse'] and d['audited']==v['audit'] and d['cache_source']==v['source'] and d['pending']==v['pending']
                                if d['audited'] and d['reuse']:assert d['cache_source']==d['source'];audit_reuse+=1
                                if d['audited'] and not d['reuse']:shared+=1
                            if p==0:assert c.updates==c.audits==len(c.pending)==0
                            # Nothing beyond the current prefix can alter earlier decisions or updates.
                            cutoff=len(orig)//2;xx=X.copy();rr=refs.copy();xx[cutoff:]+=1000;rr[cutoff:]-=1000
                            altered=A.Controller(H,24,1.,lambda x,t:rr[lookup[int(t)]].copy(),tail,fit,spec,seed)
                            other=np.stack([altered(x,t) for x,t in zip(xx,orig)])
                            assert np.array_equal(actual[:cutoff],other[:cutoff])
                            rows.append(dict(stride=stride,H=H,mode=mode,tail=tailname,p=p,epsilon=epsilon,updates=c.updates,queries=c.queries,pending=len(c.pending),max_error=err))
    assert audit_reuse>0 and shared>0
    A.OUT.mkdir(exist_ok=True)
    result=dict(cases=len(rows),source_sha256=G.sha(A.__file__),check_source_sha256=G.sha(__file__),protocol_sha256=G.sha(A.PLAN),max_prediction_error=max_error,
        audited_reuse_without_cache_warming=audit_reuse,shared_foreground_audit_queries=shared,checks=rows,passed=True,
        scope='Independent synthetic trajectory/RLS oracle and future-context prefix checks; real selection replay remains required')
    (A.OUT/'preflight.json').write_text(json.dumps(result,indent=2)+'\n');print('PREFLIGHT',len(rows),'cases; max prediction error',max_error,flush=True)

if __name__=='__main__':check()
