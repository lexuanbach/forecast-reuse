"""Comparator-aligned selection with a predeclared temporal-block robustness ablation."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(v,'1')
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import sim
from prep import FULL,build_stream,subset,depth_of_name
from train import load_models
from evaluate import load_sel,summarize
from historical_block_queue import run_queue,RAW_STEP_US
from historical_nonlinear_features import causal_features,legacy_view
from historical_cheaproutes import persistence,seasonal
ROOT=Path(C.RESULTS);OUT=ROOT/'historical_guard';RULES=['mean','block'];KEYS=['mase','iscore','coverage','c_total','audit_rate']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stem(a,root=OUT):return root/f'{a.dataset}_H{a.horizon}_s{a.seed}_wall'
def compare(row,ref):return max(row['mase']/ref['mase']/1.02-1,row['iscore']/ref['iscore']/1.05-1,.88-row['coverage'])
class Engine:
    def __init__(self,a):
        self.a=a;base=stem(a,ROOT/'historical_nonlinear');path=base.with_name(base.name+'_selection.json')
        self.prior=json.loads(path.read_text());self.prior_sha=sha(path)
        assert self.prior_sha==path.with_suffix('.sha256').read_text().strip()
        self.meta=self.prior['extension'];self.U=self.prior['effective_unit_costs'];self.R=self.meta['routes']
        self.sel,self.arr=load_sel(a.dataset,a.horizon,a.seed)
        self.names=list(dict.fromkeys(self.sel['routes']+['small']+list(self.sel['best_at'].values())))
        self.depth={r:depth_of_name(r) for r in self.names};self.depth.update(persistence=-1,seasonal=-2)
        self.arr.update(W0=np.array(self.meta['W0']),P0=np.array(self.meta['P0']),w_casc=np.array(self.meta['cascade_weights']))
        self.d=D.load(a.dataset);self.big,self.small=load_models(a.dataset,a.horizon,a.seed)
        self.fn=(np.array(self.sel['feat_mu']),np.array(self.sel['feat_sd']));self.roll=(self.sel['roll_W'],self.sel['roll_psi'])
    def augment(self,S):
        q=self.meta;raw=np.stack([causal_features(x,S.season,t)[0] for x,t in zip(S.X,S.orig)])
        h=(raw-np.array(q['feature_mu']))/np.array(q['feature_sd'])
        for i,layer in enumerate(q['layers']):
            h=h@np.array(layer['weight'])+np.array(layer['bias'])
            if i<2:h=np.tanh(h)
        h=h*np.array(q['target_sd'])+np.array(q['target_mu']);S.F=np.c_[np.ones(S.n),h];S.Fraw=S.F.copy()
        for name,fn in [('persistence',persistence),('seasonal',seasonal)]:
            S.preds[name]=np.stack([fn(x,S.H,S.season) for x in S.X]);S.loss[name]=np.abs(S.Y-S.preds[name]).mean(1)/S.scale
        return S
    def streams(self,split):
        out=[self.augment(build_stream(self.d,self.big,self.small,split,self.a.horizon,'clean',k,self.names,feat_norm=self.fn)) for k in range(len(self.d['eval_idx']))]
        return [subset(s,s.n//2,s.n) for s in out] if split=='val' else out
    def evaluate(self,spec,streams,splitcode):
        measurements=[];parts=[]
        for k,S in enumerate(streams):
            fam=spec['family']
            if fam=='static':o=sim.run_static(S,spec['route'],self.R,self.U,self.depth)
            elif fam in ['cascade','legacy_cascade']:
                if fam=='legacy_cascade':
                    old=self.meta['legacy_cascade'];L=legacy_view(S,old)
                    o=sim.run_cascade(L,self.R,old['U'],self.depth,np.array(old['w']),spec['tau'])
                else:o=sim.run_cascade(S,self.R,self.U,self.depth,self.arr['w_casc'],spec['tau'])
                o['route']=np.where(o['route']==len(self.R)-1,len(self.R)-1,self.R.index('small'))
            else:
                coins=np.random.default_rng([7901,splitcode,self.a.horizon,k]).random(S.n)
                o,diag,_=run_queue(S,self.R,self.U,self.depth,self.arr['W0'],self.arr['P0'],spec['eps'],spec['p'],'0',coins,
                    RAW_STEP_US[self.a.dataset]*S.stride,audit=spec['audit'],block=spec['block'],
                    block_cost=self.prior['audit_decision_timing']['median_us'])
                assert diag['feasible_foreground']
            pars=dict(q0=self.arr['q0']*spec['qscale'],gamma=self.sel['qt_gamma']*spec['gscale'])
            cal=sim.calibrate(S,o['yhat'],'0','qt',pars,self.U);m,per=summarize(S,o,cal,self.R,self.roll);measurements.append(m)
            parts.append([{key:float(per[field][ix].mean()) for key,field in [('mase','loss'),('iscore','is_'),('coverage','cov'),('c_total','cost')]}
                for ix in np.array_split(np.arange(S.n),4)])
        result={key:float(np.mean([m[key] for m in measurements])) for key in KEYS}
        result['quarters']=[{key:float(np.mean([p[i][key] for p in parts])) for key in parts[0][0]} for i in range(4)]
        return result

def develop(a):
    start=time.time();OUT.mkdir(exist_ok=True);p=stem(a).with_name(stem(a).name+'_selection.json')
    if p.exists():print('Preserving',p,flush=True);return
    e=Engine(a);streams=e.streams('val');rows=[];maxerr=0.;prior=e.prior
    baseline=prior['selected']['comparator'];ref=prior['full_reference'];cmp=e.evaluate(baseline['spec'],streams,0)
    assert max(abs(cmp[k]-baseline[k]) for k in KEYS)<1e-8
    for old in prior['validation_rows']:
        m=e.evaluate(old['spec'],streams,0);error=max(abs(m[k]-old[k]) for k in KEYS);maxerr=max(maxerr,error)
        assert error<1e-8,(a,old['spec'],error)
        vm=max(compare(m,ref),compare(m,cmp));vb=max(vm,*[compare(x,y) for x,y in zip(m['quarters'],cmp['quarters'])])
        rows.append(dict(spec=old['spec'],prior_feasible=old['feasible'],mean_violation=vm,block_violation=vb,**m))
    selected={}
    for rule in RULES:
        selected[rule]={}
        for fam in ['all','one','zero']:
            candidates=[r for r in rows if r['spec']['family']==fam];key=rule+'_violation';feasible=[r for r in candidates if r[key]<=1e-12]
            pick=min(feasible,key=lambda r:(r['c_total'],r['mase'])) if feasible else min(candidates,key=lambda r:(r[key],r['c_total']))
            selected[rule][fam]=dict(pick,feasible=bool(feasible))
    record=dict(args=vars(a),selected=selected,comparator=dict(baseline,quarters=cmp['quarters']),full_reference=ref,candidates=rows,
        prior_selection_sha256=e.prior_sha,max_validation_replay_error=maxerr,seconds=time.time()-start,source_sha256=sha(__file__),
        status='Both selectors frozen before any new test construction; prior studies reused the real streams')
    p.write_text(json.dumps(record,indent=2)+'\n');p.with_suffix('.sha256').write_text(sha(p)+'\n')
    print('DEVELOP',a.dataset,a.horizon,a.seed,round(time.time()-start,1),{r:{f:v['feasible'] for f,v in z.items()} for r,z in selected.items()},flush=True)

def evaluate(a):
    start=time.time();p=stem(a).with_name(stem(a).name+'_selection.json');s=json.loads(p.read_text());digest=sha(p)
    assert digest==p.with_suffix('.sha256').read_text().strip()
    files=list(OUT.glob('*_selection.json'));assert len(files)==24
    for f in files:assert sha(f)==f.with_suffix('.sha256').read_text().strip()
    e=Engine(a);assert e.prior_sha==s['prior_selection_sha256'];streams=e.streams('test');cache={}
    for rule in RULES:
        out=ROOT/('historical_guard_'+rule);out.mkdir(exist_ok=True);base=stem(a,out)
        if base.with_suffix('.json').exists():continue
        choices=dict(s['selected'][rule],comparator=s['comparator']);rows=[]
        for fam,r in choices.items():
            key=json.dumps(r['spec'],sort_keys=True)
            if key not in cache:cache[key]=e.evaluate(r['spec'],streams,1)
            m=cache[key];rows.append(dict(dataset=a.dataset,H=a.horizon,seed=a.seed,ledger='wall',family=fam,
                validation_feasible=r['feasible'],**{k:m[k] for k in KEYS}))
        pd.DataFrame(rows).to_csv(base.with_suffix('.csv'),index=False)
        dest=base.with_name(base.name+'_selection.json');dest.write_bytes(p.read_bytes());dest.with_suffix('.sha256').write_text(digest+'\n')
        base.with_suffix('.json').write_text(json.dumps(dict(args=vars(a),rule=rule,selection_sha256=digest,
            source_sha256=sha(__file__),seconds=time.time()-start,note='Reused real tests, original gates unchanged'),indent=2)+'\n')
    print('EVALUATE',a.dataset,a.horizon,a.seed,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['develop','evaluate']);p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    torch.set_num_threads(1);(develop if a.stage=='develop' else evaluate)(a)
