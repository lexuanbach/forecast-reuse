"""Independent scalar forecasts, normal-equation updates and selection checks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import historical_reuse_bounded as B
import historical_reuse_adaptive as A
import historical_reuse_adaptive_checks as C
import historical_guard as G
import historical_reference as R
import historical_reuse_runtime as V
OUT=B.OUT/'verification'

def oracle(orig,X,Y,refs,H,season,scale,tail,fit,spec,coins,cap_raw=None,periodic=None,period=None):
    w=np.array(fit['w']);precision=np.eye(4);rhs=w.copy();mu=np.array(fit['mu']);sd=np.array(fit['sd']);cache=None;last=-1;pending=[];updates=[];queries=[];pred=[];decisions=[]
    for i,t in enumerate(orig):
        due=[z for z in pending if orig[z[0]]+H<=t];pending=[z for z in pending if orig[z[0]]+H>t]
        for j,phi,cached,reference in due:
            age=int(t-orig[j]);truth=X[i,-age:None if age==H else H-age];assert np.array_equal(truth,Y[j])
            gap=float(sum(abs(cached[h]-truth[h])-abs(reference[h]-truth[h]) for h in range(H))/(H*scale))
            precision=.995*precision+np.outer(phi,phi);rhs=.995*rhs+phi*gap;w=np.linalg.solve(precision,rhs)
            updates.append(dict(i=i,index=j,w=w.copy(),P=np.linalg.inv(precision)))
        age=H if last<0 else int(t-orig[last]);eligible=last>=0 and 0<age<H;forced=last>=0 and cap_raw is not None and age>=cap_raw;cached=None;phi=None
        if eligible:
            shift=tail['correction']*(X[i,-1]-cache[age-1]);cached=np.empty(H);m=min(season,len(X[i]))
            for h in range(H):
                if h<H-age:cached[h]=cache[h+age]+shift
                elif tail['tail']=='hold':cached[h]=cache[-1]+shift
                elif tail['tail']=='seasonal':cached[h]=X[i,-m+h%m]
                else:cached[h]=cache[-1]+shift+X[i,-m+h%m]-X[i,-m+(H-age-1)%m]
            innovation=(X[i,-1]-cache[age-1])/scale;phi=(np.array([1.,age/H,innovation,abs(innovation)])-mu)/sd
            reuse=(spec['epsilon'] is None or phi@w<=spec['epsilon']) and not forced
        else:reuse=False
        if periodic=='global':reuse=eligible and i%period!=0
        elif periodic=='age':reuse=eligible and not forced
        audited=eligible and coins[i]<spec['p'] and periodic is None
        if not reuse or audited:queries.append(i)
        if reuse:pred.append(cached.copy())
        else:cache=refs[i].copy();last=i;pred.append(cache.copy())
        if audited:pending.append((i,phi.copy(),cached.copy(),refs[i].copy()))
        decisions.append(dict(reuse=bool(reuse),audit=bool(audited),source=int(orig[last]),forced=bool(forced)))
    return dict(pred=np.stack(pred),queries=queries,updates=updates,decisions=decisions,pending=len(pending))

def preflight():
    rows=[];maxerr=0.;maxw=0.;maxP=0.;maxold=0.;audited_reuse=0;updates=0
    for stride in [1,2,4]:
      for H in [24,96]:
        orig=np.arange(340,580,stride);grid=np.arange(1000);y=np.sin(grid*.07)+.2*np.cos(grid*.11);X=np.stack([y[t-336:t] for t in orig]);Y=np.stack([y[t:t+H] for t in orig]);refs=Y+.1*np.cos(orig[:,None]*.13)
        for tailname in ['hold','seasonal','anchored']:
          tail=dict(tail=tailname,correction=.5);fit=dict(mu=[0.,.2,0.,.2],sd=[1.,.3,.5,.5],w=[.02,.03,-.03,.1])
          for cap in B.CAPS:
            for p in [0.,.05,1.]:
              for eps in [.01,None]:
                spec=dict(p=p,epsilon=eps);seed=[94109,stride,H];coins=np.random.default_rng(seed).random(len(orig));seen=[];lookup={int(t):i for i,t in enumerate(orig)}
                def query(x,t):i=lookup[int(t)];seen.append(i);return refs[i].copy()
                c=B.Bounded(H,24,1.,query,tail,fit,spec,seed,True,cap_raw=cap*stride);pred=np.stack([c(x,t) for x,t in zip(X,orig)]);v=oracle(orig,X,Y,refs,H,24,1.,tail,fit,spec,coins,cap_raw=cap*stride)
                error=float(np.max(np.abs(pred-v['pred'])));maxerr=max(maxerr,error);assert error<1e-9 and seen==v['queries'] and c.updates==len(v['updates']) and len(c.pending)==v['pending']
                actual=[z for z in c.events if z['kind']=='update'];decisions=[z for z in c.events if z['kind']=='decision']
                for u,w in zip(actual,v['updates']):
                    assert (u['i'],u['index'])==(w['i'],w['index']);maxw=max(maxw,float(np.max(np.abs(u['w_after']-w['w']))));maxP=max(maxP,float(np.max(np.abs(u['P_after']-w['P']))));updates+=1
                for u,w in zip(decisions,v['decisions']):
                    assert (u['reuse'],u['audited'],u['cache_source'],u['cap_forced'])==(w['reuse'],w['audit'],w['source'],w['forced'])
                    if u['reuse'] and u['audited']:assert u['cache_source']==u['source'];audited_reuse+=1
                # Same rules with no cap reproduce the preceding policy and independent oracle.
                aa=A.Controller(H,24,1.,lambda x,t:refs[lookup[int(t)]].copy(),tail,fit,spec,seed);bb=B.Bounded(H,24,1.,lambda x,t:refs[lookup[int(t)]].copy(),tail,fit,spec,seed)
                ap=np.stack([aa(x,t) for x,t in zip(X,orig)]);bp=np.stack([bb(x,t) for x,t in zip(X,orig)]);assert np.array_equal(ap,bp)
                ov=C.oracle(orig,X,Y,refs,H,24,1.,tail,fit,spec,coins);maxold=max(maxold,float(np.max(np.abs(ap-ov['pred']))));assert maxold<1e-10
                cutoff=len(orig)//2;xx=X.copy();rr=refs.copy();xx[cutoff:]+=100;rr[cutoff:]-=100
                altered=B.Bounded(H,24,1.,lambda x,t:rr[lookup[int(t)]].copy(),tail,fit,spec,seed,cap_raw=cap*stride);other=np.stack([altered(x,t) for x,t in zip(xx,orig)]);assert np.array_equal(pred[:cutoff],other[:cutoff])
                if eps is None:
                    periodic=B.AgePeriodic(H,24,lambda x,t:refs[lookup[int(t)]].copy(),tail,cap*stride);pp=np.stack([periodic(x,t) for x,t in zip(X,orig)]);assert np.array_equal(pp,pred)
                if cap==1:assert np.array_equal(pred,refs)
                rows.append(dict(stride=stride,H=H,tail=tailname,cap=cap,p=p,epsilon=eps,queries=len(seen),updates=len(actual),max_error=error))
    assert maxw<1e-7 and maxP<1e-7 and audited_reuse>0 and updates>0
    B.OUT.mkdir(exist_ok=True);d=dict(passed=True,cases=len(rows),max_prediction_error=maxerr,max_normal_weight_error=maxw,max_normal_covariance_error=maxP,old_oracle_max_error=maxold,audited_reuse_without_cache_warming=audited_reuse,normal_equation_updates=updates,rows=rows,source_sha256=G.sha(B.__file__),checker_sha256=G.sha(__file__),protocol_sha256=G.sha(B.PLAN));(B.OUT/'preflight.json').write_text(json.dumps(d,indent=2)+'\n');print('PREFLIGHT',len(rows),maxerr,maxw,maxP,flush=True)

def verify(a):
    torch.set_num_threads(1);p=B.path(a);d=json.loads(p.read_text());assert G.sha(p)==p.with_suffix('.sha256').read_text().strip() and d['source_sha256']==G.sha(B.__file__)
    for n,h in d['input_sha256'].items():assert G.sha(n)==h
    for n,h in d['output_sha256'].items():assert G.sha(p.parent/n)==h
    e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')];z=np.load(p.with_suffix('.npz'));old=np.load(B.prior(a).with_suffix('.npz'));checks=[];maxerr=0.
    frame=pd.read_csv(p.with_suffix('.csv'));assert len(frame)==115*3*len(streams)
    for k,S in enumerate(streams):
        for b in d['boundaries'][k]:
            valid=[i for i in range(b['lo'],b['hi']) if int(S.orig[i]+S.H)<=b['boundary']];assert valid==b['indices'] and valid and b['n']==len(valid)
        refs=z[f'reference|stream{k}|pred'];assert np.array_equal(refs,old[f'reference|stream{k}|pred'])
        for family,chosen in d['selected'].items():
            name=chosen['name'];case=chosen['case'];pred=z[f'{name}|stream{k}|pred'];half=z[f'{name}|stream{k}|half'];assert B.digest(pred)==d['output_hashes'][f'{name}|stream{k}']['pred']
            if case['kind']=='static':assert np.array_equal(pred,old[f'{name}|stream{k}|pred']);continue
            spec=case.get('policy',dict(p=0.,epsilon=None));cap=case.get('cap');mode={'age_periodic':'age','periodic':'global'}.get(case['kind']);coins=np.random.default_rng(A.seed_for(a,k,0)).random(S.n)
            v=oracle(S.orig,S.X,S.Y,refs,S.H,S.season,S.scale,d['tail'],d['fit'],spec,coins,cap_raw=None if cap is None else cap*S.stride,periodic=mode,period=case.get('period'))
            error=float(np.max(np.abs(pred-v['pred'])));maxerr=max(maxerr,error);assert error<1e-9
            if case['kind'] in ['adaptive','bounded','age_periodic']:
                diag=d['diagnostics'][name][k];assert diag['queries']==len(v['queries']) and diag['updates']==len(v['updates']) and diag['audits']==sum(q['audit'] for q in v['decisions'])
            checks.append(dict(family=family,stream=k,oracle_error=error,queries=len(v['queries']),updates=len(v['updates'])))
    # Independent decision-rule and cost aggregation; no call to the producer's selector.
    for name,m in d['metrics'].items():
        costs=[]
        for k in range(len(streams)):costs.append(float(np.median(frame[(frame.method==name)&(frame.stream==k)].us_per_origin)))
        assert abs(float(np.mean(costs))-m['c_total'])<1e-10
        violations=[]
        for row,ref in [(m,d['full_reference']),(m,d['metrics']['reference'])]+list(zip(d['block_metrics'][name],d['block_metrics']['reference'])):
            violations.extend([row['mase']/ref['mase']/1.02-1,row['iscore']/ref['iscore']/1.05-1,.88-row['coverage']])
        assert abs(max(violations)-m['violation'])<1e-12 and (max(violations)<=1e-12)==m['feasible']
        opts=d['calibration_options'][name];ok=[x for x in opts if x['coverage']>=.88];best=sorted(ok or opts,key=lambda x:x['iscore'])[0];assert d['cases'][name]['cal']=={k:best[k] for k in ['qscale','gscale']}
    for family,chosen in d['selected'].items():
        names=[]
        for n,c in d['cases'].items():
            good=(family=='nonreuse' and c['kind']=='static') or (family=='periodic' and c['kind'] in ['periodic','age_periodic']) or (family=='unbounded_p0.05' and c['kind']=='adaptive' and c['policy']['p']==.05) or (family in ['p0','p0.05'] and c['kind'] in ['adaptive','bounded'] and c['policy']['p']==float(family[1:]))
            if good:names.append(n)
        good=[n for n in names if d['metrics'][n]['feasible']];score=lambda n:(d['metrics'][n]['c_total'],d['metrics'][n]['mase'],n) if good else (d['metrics'][n]['violation'],d['metrics'][n]['c_total'],n)
        assert sorted(good or names,key=score)[0]==chosen['name'] and bool(good)==chosen['feasible']
    OUT.mkdir(exist_ok=True);result=dict(args=vars(a),passed=True,source_sha256=G.sha(__file__),producer_sha256=G.sha(B.__file__),selection_sha256=G.sha(p),checks=checks,max_oracle_error=maxerr,candidates_checked=115,scope='Independent selected trajectories and every cost/temporal feasibility/calibration/selection decision; development only');(OUT/p.name).write_text(json.dumps(result,indent=2)+'\n');print('VERIFIED',a.dataset,a.horizon,a.seed,maxerr,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args();preflight() if a.dataset=='check' else verify(a)
