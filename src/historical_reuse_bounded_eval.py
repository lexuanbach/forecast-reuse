"""Frozen adaptive-reuse evaluation with complete actual host computation."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,platform,datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sim
import historical_reuse_adaptive as A
import historical_reuse_bounded as B
import historical_reuse_bounded_quality as QV
import historical_reuse_bounded_checks as I
import historical_reuse_bounded_checks as C
import historical_reuse_bounded_controls as M
import historical_reuse_runtime as V
import historical_reference as R
import historical_guard as G

OUT=G.ROOT/'historical_reuse_bounded_eval'
PLAN=M.PLAN
FREEZE=B.OUT/'all_selections_frozen.json'

def freeze():
    selections={};checks={};quality_checks={};controls={};control_checks={}
    for ds in ['ETTh1','ETTm1','Electricity','Weather']:
        for H in [24,96]:
            for seed in range(3):
                a=argparse.Namespace(dataset=ds,horizon=H,seed=seed)
                p=B.path(a);v=I.OUT/p.name
                d=json.loads(p.read_text());z=json.loads(v.read_text());digest=G.sha(p)
                assert digest==p.with_suffix('.sha256').read_text().strip()==z['selection_sha256']
                assert d['source_sha256']==G.sha(B.__file__) and d['protocol_sha256']==G.sha(B.PLAN)
                assert z['source_sha256']==G.sha(I.__file__) and z['producer_sha256']==G.sha(B.__file__) and z['passed']
                q=QV.OUT/p.name;qc=json.loads(q.read_text());assert qc['passed'] and qc['selection_sha256']==digest and qc['source_sha256']==G.sha(QV.__file__)
                selections[str(p)]=digest;checks[str(v)]=G.sha(v);quality_checks[str(q)]=G.sha(q)
                mp=M.path(a);mv=M.OUT/'verification'/mp.name;md=json.loads(mp.read_text());mc=json.loads(mv.read_text())
                assert md['selection_sha256']==digest and md['source_sha256']==G.sha(M.__file__) and md['protocol_sha256']==G.sha(M.PLAN)
                assert mc['passed'] and mc['selection_sha256']==G.sha(mp) and mc['original_selection_sha256']==digest and mc['source_sha256']==G.sha(M.__file__)
                controls[str(mp)]=G.sha(mp);control_checks[str(mv)]=G.sha(mv)
    if FREEZE.exists():
        old=json.loads(FREEZE.read_text());assert old['selections']==selections and old['checks']==checks and old['quality_checks']==quality_checks and old['controls']==controls and old['control_checks']==control_checks
        assert old['evaluation_protocol_sha256']==G.sha(PLAN);print('Preserving global freeze',flush=True);return
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selections=selections,checks=checks,quality_checks=quality_checks,controls=controls,control_checks=control_checks,
        protocol_sha256=G.sha(B.PLAN),evaluation_protocol_sha256=G.sha(PLAN),source_sha256=G.sha(__file__),
        scope='All 24 development choices and independent checks frozen before this study constructs test streams')
    FREEZE.write_text(json.dumps(record,indent=2)+'\n');print('FROZEN',len(selections),'selections and',len(checks),'independent checks',flush=True)

def evaluate(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);p=G.stem(a,OUT).with_suffix('.json')
    if p.exists():print('Preserving',p,flush=True);return
    f=json.loads(FREEZE.read_text());assert len(f['selections'])==len(f['checks'])==24
    assert f['evaluation_protocol_sha256']==G.sha(PLAN) and f['protocol_sha256']==G.sha(B.PLAN)
    assert f['source_sha256']==G.sha(__file__)
    for name,digest in {**f['selections'],**f['checks'],**f['quality_checks'],**f['controls'],**f['control_checks']}.items():assert G.sha(name)==digest
    selection=B.path(a);d=json.loads(selection.read_text());old=json.loads(B.prior(a).read_text());oldarchive=G.ROOT/'historical_reuse_adaptive_eval'/G.stem(a,OUT).with_suffix('.npz').name;previous=np.load(oldarchive)
    assert d['source_sha256']==G.sha(B.__file__)
    for name,digest in d['input_sha256'].items():assert G.sha(name)==digest
    mp=M.path(a);md=json.loads(mp.read_text());assert md['source_sha256']==G.sha(M.__file__) and md['protocol_sha256']==G.sha(M.PLAN)
    for name,digest in md['input_sha256'].items():assert G.sha(name)==digest
    start=time.time();e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=e.streams('test')
    cases={name:d['cases'][name] for name in ['reference','persistence','seasonal','small','full']}
    eligibility={name:d['metrics'][name]['feasible'] for name in cases}
    for name in ['periodic','p0','p0.05','unbounded_p0.05']:
        cases[name]=d['selected'][name]['case'];eligibility[name]=d['selected'][name]['feasible']
    for name in M.STATIC:
        key='matched_'+name;cases[key]=md['cases'][key];eligibility[key]=md['metrics'][key]['feasible']
    for family in ['p0.05','periodic']:
        cases['legacy_'+family]=old['selected'][family]['case'];eligibility['legacy_'+family]=old['selected'][family]['feasible']
    assert len(cases)==16
    fullspec=next(r['spec'] for r in e.old.prior['validation_rows'] if r['spec']['family']=='static' and r['spec']['route']=='full')
    arrays={};quality={};raw=[];checks=[];diags=[];original_full=[]
    with torch.inference_mode():
        for name,case in cases.items():
            ms=[]
            for k,S in enumerate(streams):
                pred,half,_,control=B.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
                offline=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*case['cal']['qscale'],gamma=e.old.sel['qt_gamma']*case['cal']['gscale']),e.U)['half']
                err=float(np.max(np.abs(half-offline)));assert err<1e-10
                checks.append(dict(method=name,stream=k,qt_max_abs=err))
                ms.append(V.metrics(S,pred,half));tag=f'{name}|stream{k}'
                arrays[tag+'|pred']=pred;arrays[tag+'|half']=half
                loss=np.abs(S.Y-pred);iscore=2*half+20*np.maximum(loss-half,0)
                arrays[tag+'|quality']=np.stack([(loss/S.scale).mean(1),(iscore/S.scale).mean(1),(loss<=half).mean(1)])
                arrays[f'stream{k}|origins']=S.orig
                if name=='full':
                    fh=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*fullspec['qscale'],gamma=e.old.sel['qt_gamma']*fullspec['gscale']),e.U)['half']
                    original_full.append(V.metrics(S,pred,fh));fe=np.abs(S.Y-pred)
                    arrays[f'original_full|stream{k}|quality']=np.stack([(fe/S.scale).mean(1),((2*fh+20*np.maximum(fe-fh,0))/S.scale).mean(1),(fe<=fh).mean(1)])
                if name.startswith('legacy_') or name in ['reference','persistence','seasonal','small','full']:
                    archive_name=name.removeprefix('legacy_')
                    assert np.array_equal(pred,previous[f'{archive_name}|stream{k}|pred']) and np.array_equal(half,previous[f'{archive_name}|stream{k}|half'])
                if name.startswith('matched_'):assert np.array_equal(pred,arrays[f'{name.removeprefix("matched_")}|stream{k}|pred'])
                if case['kind']!='static':
                    coins=np.random.default_rng(A.seed_for(a,k,1)).random(S.n);reference=arrays[f'reference|stream{k}|pred']
                    spec=case.get('policy',dict(p=0.,epsilon=None));cap=case.get('cap');mode={'age_periodic':'age','periodic':'global'}.get(case['kind'])
                    oracle=C.oracle(S.orig,S.X,S.Y,reference,S.H,S.season,S.scale,d['tail'],d['fit'],spec,coins,cap_raw=None if cap is None else cap*S.stride,periodic=mode,period=case.get('period'))
                    difference=float(np.max(np.abs(pred-oracle['pred'])));assert difference<1e-9
                    if control is not None:assert control.queries==len(oracle['queries']) and control.updates==len(oracle['updates'])
                    checks.append(dict(method=name,stream=k,independent_trajectory_max_abs=difference,queries=len(oracle['queries']),updates=len(oracle['updates'])))
                    diags.append(dict(method=name,stream=k,n=S.n,queries=len(oracle['queries']),audits=sum(q['audit'] for q in oracle['decisions']),updates=len(oracle['updates']),pending=oracle['pending']))
            quality[name]={key:float(np.mean([m[key] for m in ms])) for key in ms[0]}
        archived=pd.read_csv(G.stem(a,R.OUT).with_suffix('.csv'));row=archived[archived.family=='comparator'].iloc[0]
        replay_error=max(abs(quality['reference'][k]-row[k]) for k in ['mase','iscore','coverage']);assert replay_error<1e-5,replay_error
        rng=np.random.default_rng(95117)
        for k,S in enumerate(streams):
            for name,case in cases.items():B.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
            for rep in range(5):
                for order,name in enumerate(rng.permutation(list(cases))):
                    case=cases[name];pred,half,elapsed,_=B.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']) and np.array_equal(half,arrays[f'{name}|stream{k}|half'])
                    raw.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
    frame=pd.DataFrame(raw)
    for name,m in quality.items():
        m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean());m['validation_feasible']=eligibility[name]
    fullref={key:float(np.mean([m[key] for m in original_full])) for key in original_full[0]}
    frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),selection_sha256=G.sha(selection),global_freeze_sha256=G.sha(FREEZE),source_sha256=G.sha(__file__),
        protocol_sha256=G.sha(PLAN),cases=cases,quality=quality,original_full_reference=fullref,original_full_calibration=fullspec,
        nonreuse_choice=md['selected_nonreuse']['name'],original_nonreuse_choice=d['selected']['nonreuse']['name'],comparator_replay_max_error=replay_error,checks=checks,diagnostics=diags,
        input_sha256={**d['input_sha256'],str(mp):G.sha(mp),str(Path(M.__file__)):G.sha(M.__file__),str(oldarchive):G.sha(oldarchive),str(B.prior(a)):G.sha(B.prior(a)),str(Path(B.__file__)):G.sha(B.__file__),str(Path(C.__file__)):G.sha(C.__file__)},output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        seconds=time.time()-start,environment=dict(platform=platform.platform(),torch=torch.__version__,threads=torch.get_num_threads(),load_average=os.getloadavg()),
        scope='Frozen choices on reused clean real tests, actual host streaming computation; no independent-confirmation or device claim')
    p.write_text(json.dumps(result,indent=2)+'\n');print('EVALUATE',a.dataset,a.horizon,a.seed,round(time.time()-start,1),{k:round(v['c_total'],2) for k,v in quality.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    freeze() if a.dataset=='freeze' else evaluate(a)
