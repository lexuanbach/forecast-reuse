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
import historical_reuse_adaptive_verify as I
import historical_reuse_adaptive_checks as C
import historical_reuse_runtime as V
import historical_reference as R
import historical_guard as G

OUT=G.ROOT/'historical_reuse_adaptive_eval'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_adaptive_evaluation.md'
FREEZE=A.OUT/'all_selections_frozen.json'

def freeze():
    selections={};checks={}
    for ds in ['ETTh1','ETTm1','Electricity','Weather']:
        for H in [24,96]:
            for seed in range(3):
                a=argparse.Namespace(dataset=ds,horizon=H,seed=seed)
                p=G.stem(a,A.OUT).with_name(G.stem(a,A.OUT).name+'_selection.json');v=G.stem(a,I.OUT).with_suffix('.json')
                d=json.loads(p.read_text());z=json.loads(v.read_text());digest=G.sha(p)
                assert digest==p.with_suffix('.sha256').read_text().strip()==z['selection_sha256']
                assert d['source_sha256']==G.sha(A.__file__) and d['protocol_sha256']==G.sha(A.PLAN)
                assert z['source_sha256']==G.sha(I.__file__) and z['oracle_sha256']==G.sha(C.__file__) and z['passed']
                selections[str(p)]=digest;checks[str(v)]=G.sha(v)
    if FREEZE.exists():
        old=json.loads(FREEZE.read_text());assert old['selections']==selections and old['checks']==checks
        assert old['evaluation_protocol_sha256']==G.sha(PLAN);print('Preserving global freeze',flush=True);return
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selections=selections,checks=checks,
        protocol_sha256=G.sha(A.PLAN),evaluation_protocol_sha256=G.sha(PLAN),source_sha256=G.sha(__file__),
        scope='All 24 development choices and independent checks frozen before this study constructs test streams')
    FREEZE.write_text(json.dumps(record,indent=2)+'\n');print('FROZEN',len(selections),'selections and',len(checks),'independent checks',flush=True)

def evaluate(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);p=G.stem(a,OUT).with_suffix('.json')
    if p.exists():print('Preserving',p,flush=True);return
    f=json.loads(FREEZE.read_text());assert len(f['selections'])==len(f['checks'])==24
    assert f['evaluation_protocol_sha256']==G.sha(PLAN) and f['protocol_sha256']==G.sha(A.PLAN)
    assert f['source_sha256']==G.sha(__file__)
    for name,digest in {**f['selections'],**f['checks']}.items():assert G.sha(name)==digest
    selection=G.stem(a,A.OUT).with_name(G.stem(a,A.OUT).name+'_selection.json');d=json.loads(selection.read_text())
    assert d['source_sha256']==G.sha(A.__file__)
    for name,digest in d['input_sha256'].items():assert G.sha(name)==digest
    start=time.time();e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=e.streams('test')
    cases={name:d['cases'][name] for name in ['reference','persistence','seasonal','small','full']}
    eligibility={name:d['metrics'][name]['feasible'] for name in cases}
    for name in ['periodic','p0','p0.05','p0.2','p1']:
        cases[name]=d['selected'][name]['case'];eligibility[name]=d['selected'][name]['feasible']
    assert len(cases)==10
    fullspec=next(r['spec'] for r in e.old.prior['validation_rows'] if r['spec']['family']=='static' and r['spec']['route']=='full')
    arrays={};quality={};raw=[];checks=[];diags=[];original_full=[]
    with torch.inference_mode():
        for name,case in cases.items():
            ms=[]
            for k,S in enumerate(streams):
                pred,half,_,control=A.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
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
                if control is not None:
                    coins=np.random.default_rng(A.seed_for(a,k,1)).random(S.n)
                    reference=arrays[f'reference|stream{k}|pred']
                    oracle=C.oracle(S.orig,S.X,S.Y,reference,S.H,S.season,S.scale,d['tail'],d['fit'],case['policy'],coins)
                    difference=float(np.max(np.abs(pred-oracle['pred'])));assert difference<1e-10
                    assert control.queries==len(oracle['queries']) and control.updates==len(oracle['updates']) and len(control.pending)==oracle['pending']
                    if oracle['updates']:assert np.max(np.abs(control.w-oracle['updates'][-1]['w']))<1e-9
                    checks.append(dict(method=name,stream=k,independent_trajectory_max_abs=difference,queries=control.queries,updates=control.updates))
                    diags.append(dict(method=name,stream=k,n=S.n,queries=control.queries,audits=control.audits,updates=control.updates,pending=len(control.pending),max_pending=control.max_pending))
            quality[name]={key:float(np.mean([m[key] for m in ms])) for key in ms[0]}
        archived=pd.read_csv(G.stem(a,R.OUT).with_suffix('.csv'));row=archived[archived.family=='comparator'].iloc[0]
        replay_error=max(abs(quality['reference'][k]-row[k]) for k in ['mase','iscore','coverage']);assert replay_error<1e-5,replay_error
        rng=np.random.default_rng(95017)
        for k,S in enumerate(streams):
            for name,case in cases.items():A.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
            for rep in range(5):
                for order,name in enumerate(rng.permutation(list(cases))):
                    case=cases[name];pred,half,elapsed,_=A.execute(S,e,case,d['tail'],d['fit'],A.seed_for(a,k,1))
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']) and np.array_equal(half,arrays[f'{name}|stream{k}|half'])
                    raw.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
    frame=pd.DataFrame(raw)
    for name,m in quality.items():
        m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean());m['validation_feasible']=eligibility[name]
    fullref={key:float(np.mean([m[key] for m in original_full])) for key in original_full[0]}
    frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),selection_sha256=G.sha(selection),global_freeze_sha256=G.sha(FREEZE),source_sha256=G.sha(__file__),
        protocol_sha256=G.sha(PLAN),cases=cases,quality=quality,original_full_reference=fullref,original_full_calibration=fullspec,
        nonreuse_choice=d['selected']['nonreuse']['name'],comparator_replay_max_error=replay_error,checks=checks,diagnostics=diags,
        input_sha256=d['input_sha256'],output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        seconds=time.time()-start,environment=dict(platform=platform.platform(),torch=torch.__version__,threads=torch.get_num_threads(),load_average=os.getloadavg()),
        scope='Frozen choices on reused clean real tests, actual host streaming computation; no independent-confirmation or device claim')
    p.write_text(json.dumps(result,indent=2)+'\n');print('EVALUATE',a.dataset,a.horizon,a.seed,round(time.time()-start,1),{k:round(v['c_total'],2) for k,v in quality.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int,nargs='?');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    freeze() if a.dataset=='freeze' else evaluate(a)
