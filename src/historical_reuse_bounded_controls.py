"""Pre-test matched calibration extension; original development records are immutable."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sim
import historical_reuse_bounded as B
import historical_reuse_adaptive as A
import historical_reuse_bounded_quality as Q
import historical_guard as G
import historical_reference as R
OUT=G.ROOT/'historical_reuse_bounded_controls'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_bounded_controls.md'
FAMILIES=['p0','p0.05','unbounded_p0.05','periodic']
STATIC=['reference','persistence','seasonal','small','full']
def path(a):return OUT/B.path(a).name
def pick(cases,metrics):
    names=[n for n,c in cases.items() if c['kind']=='static'];good=[n for n in names if metrics[n]['feasible']]
    name=min(good,key=lambda n:(metrics[n]['c_total'],metrics[n]['mase'],n)) if good else min(names,key=lambda n:(metrics[n]['violation'],metrics[n]['c_total'],n))
    return dict(name=name,feasible=bool(good),case=cases[name],metrics=metrics[name])
def develop(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);p=path(a)
    if p.exists():print('Preserving',p,flush=True);return
    sp=B.path(a);d=json.loads(sp.read_text());assert G.sha(sp)==sp.with_suffix('.sha256').read_text().strip()
    z=np.load(sp.with_suffix('.npz'));e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')]
    cases={n:copy.deepcopy(d['cases'][n]) for n in STATIC};metrics={n:copy.deepcopy(d['metrics'][n]) for n in STATIC};bm={n:d['block_metrics'][n] for n in STATIC};options={};arrays={};checks=[];raw=[];start=time.time()
    for fam in FAMILIES:
        cases[fam]=copy.deepcopy(d['selected'][fam]['case']);metrics[fam]=copy.deepcopy(d['selected'][fam]['metrics']);bm[fam]=d['block_metrics'][d['selected'][fam]['name']]
    for name in list(cases):
        oldname=d['selected'][name]['name'] if name in FAMILIES else name
        for k in range(len(streams)):
            for key in ['pred','half']:arrays[f'{name}|stream{k}|{key}']=z[f'{oldname}|stream{k}|{key}']
    with torch.inference_mode():
        for oldname in STATIC:
            name='matched_'+oldname;preds=[z[f'{oldname}|stream{k}|pred'] for k in range(len(streams))]
            cal,rows=B.calibration(e,streams,preds,d['boundaries']);cases[name]=dict(copy.deepcopy(cases[oldname]),cal=cal);options[name]=rows;mm=[];bb=[[] for _ in range(3)]
            for k,(S,pred) in enumerate(zip(streams,preds)):
                half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*cal['qscale'],gamma=e.old.sel['qt_gamma']*cal['gscale']),e.U)['half']
                arrays[f'{name}|stream{k}|pred']=pred;arrays[f'{name}|stream{k}|half']=half;mm.append(B.score(S,pred,half))
                for j,b in enumerate(d['boundaries'][k]):bb[j].append(B.score(S,pred,half,b['indices']))
            m=B.mean_scores(mm);bm[name]=[B.mean_scores(x) for x in bb];whole=max(G.compare(m,d['full_reference']),G.compare(m,d['metrics']['reference']));block=max(G.compare(x,y) for x,y in zip(bm[name],d['block_metrics']['reference']))
            m.update(whole_violation=whole,block_violation=block,violation=max(whole,block),feasible=max(whole,block)<=1e-12);metrics[name]=m
        rng=np.random.default_rng(97117)
        for k,S in enumerate(streams):
            for rep in range(3):
                for order,name in enumerate(rng.permutation(list(cases))):
                    pred,half,elapsed,_=B.execute(S,e,cases[name],d['tail'],d['fit'],A.seed_for(a,k,0));assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']);err=float(np.max(np.abs(half-arrays[f'{name}|stream{k}|half'])));assert err<1e-10
                    raw.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
                    if rep==0:checks.append(dict(method=name,stream=k,qt_max_abs=err))
    frame=pd.DataFrame(raw)
    for name,m in metrics.items():m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean())
    selected=pick(cases,metrics);frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),cases=cases,metrics=metrics,block_metrics=bm,calibration_options=options,selected_nonreuse=selected,original_nonreuse=d['selected']['nonreuse']['name'],checks=checks,selection_sha256=G.sha(sp),source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),input_sha256={str(x):G.sha(x) for x in [sp,sp.with_suffix('.npz'),PLAN,Path(B.__file__),Path(Q.__file__)]},output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.npz','.csv']},seconds=time.time()-start,scope='Development only: five equally calibrated static controls, frozen reuse choices and matched serial timing')
    p.write_text(json.dumps(result,indent=2)+'\n');print('MATCHED CONTROLS',a.dataset,a.horizon,a.seed,selected['name'],selected['feasible'],round(result['seconds'],1),flush=True)
def verify(a):
    torch.set_num_threads(1);p=path(a);d=json.loads(p.read_text());old=json.loads(B.path(a).read_text());z=np.load(p.with_suffix('.npz'));e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')];err=0.;frame=pd.read_csv(p.with_suffix('.csv'))
    assert d['source_sha256']==G.sha(__file__) and d['protocol_sha256']==G.sha(PLAN)
    for name,h in d['input_sha256'].items():assert G.sha(name)==h
    for name,h in d['output_sha256'].items():assert G.sha(p.parent/name)==h
    def compare(rows,expected):
        nonlocal err
        for key in ['mase','iscore','coverage']:
            delta=abs(float(np.mean([x[key] for x in rows]))-expected[key]);err=max(err,delta);assert delta<1e-10
    for name,case in d['cases'].items():
        mm=[];bb=[[] for _ in range(3)]
        for k,S in enumerate(streams):
            pred=z[f'{name}|stream{k}|pred'];half=z[f'{name}|stream{k}|half'];mm.append(Q.metrics(S,pred,half,slice(None)))
            oldname=old['selected'][name]['name'] if name in FAMILIES else name.removeprefix('matched_')
            assert B.digest(pred)==old['output_hashes'][f'{oldname}|stream{k}']['pred']
            for j,b in enumerate(old['boundaries'][k]):bb[j].append(Q.metrics(S,pred,half,np.array(b['indices'])))
        compare(mm,d['metrics'][name])
        for rows,expected in zip(bb,d['block_metrics'][name]):compare(rows,expected)
        for option in d['calibration_options'].get(name,[]):
            rows=[]
            for k,S in enumerate(streams):
                pred=z[f'{name}|stream{k}|pred'];half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*option['qscale'],gamma=e.old.sel['qt_gamma']*option['gscale']),e.U)['half'];rows.append(Q.metrics(S,pred,half,np.array(old['boundaries'][k][0]['indices'])))
            compare(rows,option)
        if name.startswith('matched_'):
            rows=d['calibration_options'][name];good=[r for r in rows if r['coverage']>=.88];opt=min(good or rows,key=lambda x:x['iscore']);assert case['cal']=={k:opt[k] for k in ['qscale','gscale']}
        m=d['metrics'][name];full=max(G.compare(m,old['full_reference']),G.compare(m,old['metrics']['reference']));block=max(G.compare(x,y) for x,y in zip(d['block_metrics'][name],old['block_metrics']['reference']));assert abs(m['violation']-max(full,block))<1e-10 and m['feasible']==(max(full,block)<=1e-12)
        cost=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean());assert abs(cost-m['c_total'])<1e-8
    names=[n for n,c in d['cases'].items() if c['kind']=='static'];good=[n for n in names if d['metrics'][n]['feasible']]
    ranked=sorted(good,key=lambda n:(d['metrics'][n]['c_total'],d['metrics'][n]['mase'],n)) if good else sorted(names,key=lambda n:(d['metrics'][n]['violation'],d['metrics'][n]['c_total'],n))
    assert d['selected_nonreuse']['name']==ranked[0] and d['selected_nonreuse']['feasible']==bool(good)
    vp=OUT/'verification'/p.name;vp.parent.mkdir(exist_ok=True);vp.write_text(json.dumps(dict(passed=True,selection_sha256=G.sha(p),original_selection_sha256=G.sha(B.path(a)),source_sha256=G.sha(__file__),max_quality_error=err,methods=14,calibration_options=45),indent=2)+'\n');print('MATCHED VERIFIED',a.dataset,a.horizon,a.seed,err,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);p.add_argument('--verify',action='store_true');a=p.parse_args();verify(a) if a.verify else develop(a)
