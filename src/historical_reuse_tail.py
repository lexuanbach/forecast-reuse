"""Validation-only tail-continuity screen; complete runtime remains unmeasured."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sim,train,config as C
import historical_reference as R
import historical_guard as G
import historical_reuse_screen as F
from historical_cheaproutes import seasonal

OUT=G.ROOT/'historical_reuse_tail'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_tail.md'
TAILS=['seasonal','hold','anchored']

def reuse(orig,X,H,season,query,period,correction,tail):
    assert tail in TAILS
    n=len(orig);pred=np.empty((n,H));fresh=np.zeros(n,bool);source=np.empty(n,int)
    last=None;cached=None
    for i,t in enumerate(orig):
        age=H if last is None else int(t-orig[last])
        if last is None or i%period==0 or age>=H:
            cached=np.asarray(query(i),dtype=float).copy();assert cached.shape==(H,)
            last=i;pred[i]=cached;fresh[i]=True
        else:
            assert 0<age<H
            keep=H-age;c=correction*(X[i,-1]-cached[age-1])
            pred[i,:keep]=cached[age:]+c
            if tail=='hold':pred[i,keep:]=cached[-1]+c
            else:
                s=seasonal(X[i],H,season)
                pred[i,keep:]=s[keep:] if tail=='seasonal' else cached[-1]+c+s[keep:]-s[keep-1]
        source[i]=last
    return pred,fresh,source

def check():
    OUT.mkdir(exist_ok=True);cases=0
    for stride in [1,2,4]:
        for H in [24,96]:
            orig=np.arange(340,420,stride);X=np.stack([np.arange(t-336,t,dtype=float) for t in orig])
            ref=orig[:,None]+np.arange(H)[None,:]+3.
            for period in [1,2,4,8,16]:
                for gain in [0.,.5,1.]:
                    for tail in TAILS:
                        seen=[]
                        def query(i):seen.append(i);return ref[i]
                        pred,fresh,source=reuse(orig,X,H,24,query,period,gain,tail)
                        assert seen==np.flatnonzero(fresh).tolist()
                        for i,t in enumerate(orig):
                            age=int(t-orig[source[i]])
                            if fresh[i]:assert np.array_equal(pred[i],ref[i]);continue
                            keep=H-age;endpoint=float(orig[source[i]]+H-1+3*(1-gain))
                            assert np.array_equal(pred[i,:keep],t+np.arange(keep)+3*(1-gain))
                            seasonal_tail=t-24+(np.arange(keep,H)%24)
                            expected=seasonal_tail if tail=='seasonal' else np.full(age,endpoint)
                            if tail=='anchored':expected+=seasonal_tail-(t-24+(keep-1)%24)
                            assert np.array_equal(pred[i,keep:],expected)
                        if period==1:assert np.array_equal(pred,ref)
                        modified=ref.copy();modified[~fresh]=1e12
                        other,flags,src=reuse(orig,X,H,24,lambda i:modified[i],period,gain,tail)
                        assert np.array_equal(pred,other) and np.array_equal(flags,fresh) and np.array_equal(src,source)
                        cut=len(orig)//2;xx=X.copy();rr=ref.copy();xx[cut:]=-1e12;rr[cut:]=1e12
                        other,_,_=reuse(orig,xx,H,24,lambda i:rr[i],period,gain,tail)
                        assert np.array_equal(pred[:cut],other[:cut]);cases+=1
    (OUT/'checks.json').write_text(json.dumps(dict(cases=cases,source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),passed=True),indent=2)+'\n')
    print('Passed',cases,'tail/alignment/causality cases',flush=True)

def run(a):
    torch.set_num_threads(1);start=time.time();OUT.mkdir(exist_ok=True)
    p=G.stem(a,OUT).with_suffix('.json')
    if p.exists():print('Preserving',p,flush=True);return
    check=json.loads((OUT/'checks.json').read_text());assert check['source_sha256']==G.sha(__file__) and check['protocol_sha256']==G.sha(PLAN)
    oldfile=G.stem(a,F.OUT).with_suffix('.json');old=json.loads(oldfile.read_text())
    prior=R.dest(a);assert G.sha(prior)==old['prior_selection_sha256']
    e=R.Engine(a,json.loads(prior.read_text())['metadata'])
    inputs={str(Path(train.model_path(a.dataset,a.horizon,a.seed,k))):G.sha(train.model_path(a.dataset,a.horizon,a.seed,k)) for k in ['big','small']}
    provenance=pd.read_csv(G.ROOT/'data_provenance.csv')
    for r in provenance[provenance.dataset==a.dataset].itertuples():
        f=Path(C.DATA)/r.file;inputs[str(f)]=G.sha(f);assert inputs[str(f)]==r.sha256
    streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')]
    baseline=old['original_comparator'];refs=[e.reference_out(s,baseline['reference']) for s in streams]
    original_arrays=np.load(oldfile.with_suffix('.npz'));rows=[];arrays={}
    configurations=[(1,0.,'seasonal')]+[(k,g,t) for k in [2,4,8,16] for g in [0.,.5,1.] for t in TAILS]
    for period,gain,tail in configurations:
        outputs=[];rates=[];ages=[]
        for k,(s,ref) in enumerate(zip(streams,refs)):
            pred,fresh,source=reuse(s.orig,s.X,s.H,s.season,lambda i:ref['yhat'][i],period,gain,tail)
            tag=f'k{period}_g{gain:g}_stream{k}'
            if tail=='seasonal':
                for name,val in [('pred',pred),('refresh',fresh),('source',source)]:assert np.array_equal(val,original_arrays[tag+'|'+name])
            tag=f'{tail}|'+tag
            for name,val in [('pred',pred),('refresh',fresh),('source',source)]:arrays[tag+'|'+name]=val
            arrays[f'stream{k}|origins']=s.orig
            out=sim.empty_out(s.n,s.H,len(e.old.R));out['yhat']=pred
            out['c_inf']=np.where(fresh,ref['c_inf'],e.old.U['scale']);out['lat']=out['c_inf'].copy();outputs.append(out)
            rates.append(float(fresh.mean()));ages.append(int((s.orig-s.orig[source]).max()))
        m=e.score(streams,outputs);violation=max(G.compare(m,old['full_reference']),G.compare(m,baseline))
        row=dict(period=period,correction=gain,tail=tail,feasible=violation<=1e-12,violation=violation,refresh_rate=float(np.mean(rates)),max_raw_age=max(ages),overhead_budget_us=.85*baseline['c_total']-m['c_total'],**m)
        if tail=='seasonal':
            previous=next(c for c in old['candidates'] if c['period']==period and c['correction']==gain)
            for key in previous:assert abs(row[key]-previous[key])<1e-10
        rows.append(row)
    feasible=[r for r in rows if r['feasible']]
    chosen=min(feasible,key=lambda r:(r['c_total'],r['mase'])) if feasible else min(rows,key=lambda r:(r['violation'],r['c_total']))
    pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),candidates=rows,chosen=chosen,original_comparator=baseline,full_reference=old['full_reference'],seconds=time.time()-start,
        source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),prior_selection_sha256=G.sha(prior),original_screen_sha256=G.sha(oldfile),
        input_sha256={**inputs,**{str(f):G.sha(f) for f in [Path(R.__file__),Path(sim.__file__),OUT/'checks.json']}},
        output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        scope='Development-only with omitted cache/routing/audit costs, not measured runtime or a test pass')
    p.write_text(json.dumps(result,indent=2)+'\n');print('DONE',a.dataset,a.horizon,a.seed,chosen['period'],chosen['tail'],chosen['feasible'],round(chosen['overhead_budget_us'],3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.dataset=='check':check()
    else:run(a)
