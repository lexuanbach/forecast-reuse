"""Frozen adaptive/periodic comparisons and paired conditional quality intervals."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
import pandas as pd
import historical_guard as G
import historical_reuse_bounded as A
import historical_reuse_bounded_eval as E
import historical_reuse_bounded_checks as I
import historical_reuse_bounded_controls as M

OUT=G.ROOT/'historical_reuse_bounded_stats'
FAMILIES=['p0','p0.05','unbounded_p0.05','periodic']

def intervals(method,baseline,block,nboot=5000):
    """Arrays per stream: (seed, metric, origin), paired common time blocks and seed draws."""
    rng=np.random.default_rng(96017);chosen=rng.integers(0,3,(nboot,3));acc=np.zeros((nboot,6))
    for m,b in zip(method,baseline):
        assert m.shape==b.shape and m.shape[:2]==(3,3)
        x=np.concatenate([m,b],axis=1);n=x.shape[2];length=min(block,n);nb=(n+length-1)//length
        widths=np.full(nb,length);widths[-1]=n-length*(nb-1)
        starts=rng.integers(0,n-length+1,(nboot,nb));end=starts+widths
        cs=np.concatenate([np.zeros((3,6,1)),np.cumsum(x,axis=2)],axis=2)
        means=((cs[:,:,end]-cs[:,:,starts]).sum(axis=3)/n).transpose(2,0,1)
        acc+=means[np.arange(nboot)[:,None],chosen].mean(axis=1)/len(method)
    samples=dict(mase_relative=acc[:,0]/acc[:,3]-1,iscore_relative=acc[:,1]/acc[:,4]-1,coverage_difference=acc[:,2]-acc[:,5])
    return {key:[float(v) for v in np.quantile(values,[.025,.975])] for key,values in samples.items()}

def aggregate():
    OUT.mkdir(exist_ok=True);rows=[];rounds=[];query_rows=[];records={};inputs={};always={k:0 for k in FAMILIES[:-1]};feasible={k:0 for k in FAMILIES}
    checksum=lambda p:inputs.update({str(p):G.sha(p)})
    freeze=json.loads(E.FREEZE.read_text());checksum(E.FREEZE);replay_max=0.;ridge_max=0.;qt_max=0.;trajectory_max=0.;fit_examples=0
    for ds in ['ETTh1','ETTm1','Electricity','Weather']:
        for H in [24,96]:
            records[(ds,H)]=[]
            for seed in range(3):
                stem=f'{ds}_H{H}_s{seed}_wall';sp=A.OUT/(stem+'_selection.json');ep=E.OUT/(stem+'.json');vp=I.OUT/(stem+'_selection.json')
                d=json.loads(sp.read_text());t=json.loads(ep.read_text())
                md=json.loads((M.OUT/sp.name).read_text())
                d['selected']['original_nonreuse']=dict(d['selected']['nonreuse'],metrics=md['metrics'][d['selected']['nonreuse']['name']])
                d['selected']['nonreuse']=md['selected_nonreuse']
                d['metrics']['reference']=md['metrics']['reference']
                for fam in FAMILIES:d['selected'][fam]['metrics']=md['metrics'][fam]
                records[(ds,H)].append((d,t,ep))
                for diag in t['diagnostics']:
                    query_rows.append(dict(dataset=ds,H=H,seed=seed,method=diag['method'],stream=diag['stream'],n=diag['n'],queries=diag['queries'],audits=diag['audits'],updates=diag['updates'],query_fraction=diag['queries']/diag['n']))
                for fam in FAMILIES:
                    selected=d['selected'][fam];feasible[fam]+=int(selected['feasible'])
                    if fam!='periodic':always[fam]+=int(selected['case']['policy']['epsilon'] is None)
                    for split in ['development','test']:
                        m=selected['metrics'] if split=='development' else t['quality'][fam]
                        full=d['full_reference'] if split=='development' else t['original_full_reference']
                        for base in ['reference','nonreuse','original_nonreuse','periodic']:
                            if base=='periodic' and fam=='periodic':continue
                            if split=='development':
                                b=d['metrics']['reference'] if base=='reference' else d['selected'][base]['metrics'];bf=d['metrics']['reference']['feasible'] if base=='reference' else d['selected'][base]['feasible']
                            else:
                                name=t['nonreuse_choice'] if base=='nonreuse' else (t['original_nonreuse_choice'] if base=='original_nonreuse' else base);b=t['quality'][name];bf=b['validation_feasible']
                            rows.append(dict(dataset=ds,H=H,seed=seed,split=split,family=fam,baseline=base,
                                validation_feasible=selected['feasible'],baseline_validation_feasible=bf,**{key:m[key] for key in ['mase','iscore','coverage','c_total']},
                                base_mase=b['mase'],base_iscore=b['iscore'],base_coverage=b['coverage'],base_cost=b['c_total'],full_mase=full['mase'],full_iscore=full['iscore']))
                raw=pd.read_csv(ep.with_suffix('.csv'))
                for rep,g in raw.groupby('rep'):
                    means=g.groupby('method').us_per_origin.mean()
                    for fam in FAMILIES:
                        for base in ['reference','nonreuse','original_nonreuse','periodic']:
                            if base=='periodic' and fam=='periodic':continue
                            baseline=t['nonreuse_choice'] if base=='nonreuse' else (t['original_nonreuse_choice'] if base=='original_nonreuse' else base)
                            rounds.append(dict(dataset=ds,H=H,seed=seed,rep=rep,family=fam,baseline=base,cost=means[fam],base_cost=means[baseline]))
    pd.DataFrame(query_rows).to_csv(OUT/'query_rates.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'paired.csv',index=False);rr=pd.DataFrame(rounds);rr.to_csv(OUT/'timing_rounds.csv',index=False)
    groups=['split','dataset','H','family','baseline'];numeric=['mase','iscore','coverage','c_total','base_mase','base_iscore','base_coverage','base_cost','full_mase','full_iscore']
    cell=frame.groupby(groups,sort=False)[numeric].mean().reset_index();flags=frame.groupby(groups,sort=False)[['validation_feasible','baseline_validation_feasible']].all().reset_index();cell=cell.merge(flags,on=groups)
    cell['saving']=1-cell.c_total/cell.base_cost;cell['mase_relative']=cell.mase/cell.base_mase-1;cell['iscore_relative']=cell.iscore/cell.base_iscore-1
    cell['full_mase_relative']=cell.mase/cell.full_mase-1;cell['full_iscore_relative']=cell.iscore/cell.full_iscore-1
    cell['comparator_quality']=(cell.mase_relative<=.02)&(cell.iscore_relative<=.05)&(cell.coverage>=.88)
    cell['quality_with_full_depth_guard']=cell.comparator_quality&(cell.full_mase_relative<=.02)&(cell.full_iscore_relative<=.05)
    cell['raw_four_conditions']=(cell.saving>=.15)&cell.comparator_quality
    cell['pass_all']=cell.raw_four_conditions&cell.validation_feasible&cell.baseline_validation_feasible
    cell['pass_with_full_depth_guard']=cell.pass_all&cell.quality_with_full_depth_guard
    cell.to_csv(OUT/'cells.csv',index=False)
    summary_rows=[]
    for (split,fam,base),g in cell.groupby(['split','family','baseline'],sort=False):
        pooled=1-g.c_total.mean()/g.base_cost.mean();passed=int(g.pass_all.sum())
        strict=int(g.pass_with_full_depth_guard.sum());raw=int(g.raw_four_conditions.sum())
        summary_rows.append(dict(split=split,family=fam,baseline=base,cells_pass=passed,cells_with_full_depth_guard=strict,raw_four_condition_cells=raw,
            pooled_saving=pooled,original_numerical_goal=bool(passed>=5 and pooled>=.15),recorded_strict_followup_goal=bool(strict>=5 and pooled>=.15)))
    summary_frame=pd.DataFrame(summary_rows);summary_frame.to_csv(OUT/'summary.csv',index=False)
    timing=rr.groupby(['dataset','H','family','baseline','rep'],sort=False)[['cost','base_cost']].mean().reset_index();timing['saving']=1-timing.cost/timing.base_cost
    timing.groupby(['dataset','H','family','baseline']).saving.agg(['min','max']).reset_index().to_csv(OUT/'timing_ranges.csv',index=False)
    bands=[]
    for (ds,H),entries in records.items():
        archives=[np.load(ep.with_suffix('.npz')) for _,_,ep in entries]
        nstreams=sum(k.endswith('|origins') for k in archives[0].files);stride={'ETTh1':1,'ETTm1':4,'Electricity':2,'Weather':4}[ds]
        for fam in FAMILIES:
            for base in ['nonreuse','periodic']:
                if base=='periodic' and fam=='periodic':continue
                m=[np.stack([z[f'{fam}|stream{k}|quality'] for z in archives]) for k in range(nstreams)]
                b=[np.stack([z[f"{entry[1]['nonreuse_choice'] if base=='nonreuse' else 'periodic'}|stream{k}|quality"] for z,entry in zip(archives,entries)]) for k in range(nstreams)]
                for mult in [1,4]:
                    band=intervals(m,b,int(np.ceil(H/stride))*mult)
                    for metric,(lo,hi) in band.items():bands.append(dict(dataset=ds,H=H,family=fam,baseline=base,block_multiplier=mult,metric=metric,lo=lo,hi=hi))
        print('BOOTSTRAP',ds,H,flush=True)
    pd.DataFrame(bands).to_csv(OUT/'quality_intervals.csv',index=False)
    (OUT/'summary.json').write_text(json.dumps(dict(outcomes=summary_rows,bootstrap_replicates=5000,bootstrap_block_multipliers=[1,4]),indent=2)+'\n')

if __name__=='__main__':aggregate()
