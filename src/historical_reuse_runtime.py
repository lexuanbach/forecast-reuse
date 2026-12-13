"""Actual causal streaming execution; validation diagnostic, not an audited learner."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ops,sim
from prep import mask_of,FULL
import historical_reference as R
import historical_guard as G
import historical_reuse_tail as T
from historical_cheaproutes import seasonal,persistence,raw_features
from historical_nonlinear_features import causal_features

OUT=G.ROOT/'historical_reuse_runtime'
PLAN=Path(__file__).parents[1]/'protocols/historical_reuse_runtime.md'

class Reference:
    def __init__(self,e,S,spec):
        self.e=e;self.S=S;self.spec=spec;self.last_route=None
        q=e.old.meta;self.mu=np.array(q['feature_mu']);self.sd=np.array(q['feature_sd'])
        self.layers=[(np.array(l['weight']),np.array(l['bias'])) for l in q['layers']]
        self.ym=np.array(q['target_mu']);self.ys=np.array(q['target_sd'])
        q=q['legacy_cascade'];self.lmu=np.array(q['mu']);self.lsd=np.array(q['sd']);self.lw=np.array(q['w'])
    def route(self,x,name):
        self.last_route=name
        if name=='persistence':return persistence(x,self.S.H,self.S.season)
        if name=='seasonal':return seasonal(x,self.S.H,self.S.season)
        xb=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))[None,:]
        model=self.e.old.small if name=='small' else self.e.old.big
        mask=None if name=='small' else mask_of(name)
        return model(xb,mask).numpy()[0].astype(float)
    def __call__(self,x,t):
        spec=self.spec
        if spec['family']=='static':return self.route(x,spec['route'])
        if spec['family']=='legacy_cascade':
            phi=(raw_features(x,self.S.season)[0]-self.lmu)/self.lsd;w=self.lw
        else:
            h=(causal_features(x,self.S.season,t)[0]-self.mu)/self.sd
            for i,(w,b) in enumerate(self.layers):
                h=h@w+b
                if i<2:h=np.tanh(h)
            phi=np.r_[1.,h*self.ys+self.ym];w=self.e.old.arr['w_casc']
        # The original cascade executes small even when it subsequently escalates.
        small=self.route(x,'small')
        return self.route(x,self.e.old.R[-1]) if float(phi@w)>spec['tau'] else small

class Online:
    def __init__(self,H,stride,season,q0,gamma,query,reuse_spec=None):
        self.H=H;self.stride=stride;self.season=season;self.query=query;self.spec=reuse_spec
        self.h=np.arange(H);self.lags=(self.h+stride)//stride;self.delta=self.lags*stride-self.h
        self.size=int(self.lags.max())+1;self.yhist=np.zeros((self.size,H));self.hhist=np.zeros_like(self.yhist)
        self.qt=ops.QT(q0,gamma*q0);self.i=0;self.cached=None;self.last_t=None;self.last_i=-1;self.fresh=False
    def step(self,x,t):
        i=self.i;js=i-self.lags;ok=js>=0;hs=self.h[ok];jj=js[ok]%self.size
        if len(hs):
            truth=x[-self.delta[ok]]
            errors=(np.abs(truth-self.yhist[jj,hs])>self.hhist[jj,hs]).astype(float)
            self.qt.update(hs,errors)
        age=self.H if self.last_t is None else int(t-self.last_t)
        c=self.spec
        self.fresh=c is None or self.cached is None or i%c['period']==0 or age>=self.H
        if self.fresh:
            pred=self.query(x,t)
            if c is not None:self.cached=pred.copy();self.last_t=int(t);self.last_i=i
        else:
            keep=self.H-age;shift=c['correction']*(x[-1]-self.cached[age-1]);pred=np.empty(self.H)
            pred[:keep]=self.cached[age:]+shift
            if c['tail']=='hold':pred[keep:]=self.cached[-1]+shift
            else:
                s=seasonal(x,self.H,self.season)
                pred[keep:]=s[keep:] if c['tail']=='seasonal' else self.cached[-1]+shift+s[keep:]-s[keep-1]
        sig=ops.scale_one(x);half,_=self.qt.issue(sig)
        slot=i%self.size;self.yhist[slot]=pred;self.hhist[slot]=half;self.i+=1
        return pred,half

def execute(S,e,refspec,cal,reuse_spec=None,callback=None):
    query=callback if callback is not None else Reference(e,S,refspec)
    runner=Online(S.H,S.stride,S.season,e.old.arr['q0']*cal['qscale'],e.old.sel['qt_gamma']*cal['gscale'],query,reuse_spec)
    pred=np.empty((S.n,S.H));half=np.empty_like(pred)
    # State allocation is outside steady-state computation, as for every comparator.
    start=time.perf_counter_ns()
    for i,t in enumerate(S.orig):pred[i],half[i]=runner.step(S.X[i],t)
    elapsed=(time.perf_counter_ns()-start)/1000
    return pred,half,elapsed

def metrics(S,pred,half):
    err=np.abs(S.Y-pred);score=2*half+20*np.maximum(err-half,0)
    return dict(mase=float(err.mean()/S.scale),iscore=float(score.mean()/S.scale),coverage=float((err<=half).mean()))

def run(a):
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);p=G.stem(a,OUT).with_suffix('.json')
    if p.exists():print('Preserving',p,flush=True);return
    src=G.stem(a,T.OUT).with_suffix('.json');d=json.loads(src.read_text())
    assert d['source_sha256']==G.sha(T.__file__) and d['protocol_sha256']==G.sha(T.PLAN)
    for name,digest in d['input_sha256'].items():assert G.sha(name)==digest
    for name,digest in d['output_sha256'].items():assert G.sha(src.parent/name)==digest
    prior=R.dest(a);assert G.sha(prior)==d['prior_selection_sha256'];e=R.Engine(a,json.loads(prior.read_text())['metadata'])
    streams=[R.sub(s,s.n//2,s.n) for s in e.streams('val')];c=d['chosen'];base=d['original_comparator'];spec=base['reference']['spec']
    cases={'reference':dict(ref=spec,cal=spec,reuse=None),'reuse':dict(ref=spec,cal=c,reuse=c)}
    for name in ['persistence','seasonal','small',FULL]:cases[name]=dict(ref=dict(family='static',route=name),cal=None,reuse=None)
    arrays={};quality={};checks=[];raw=[];old_arrays=np.load(src.with_suffix('.npz'))
    with torch.inference_mode():
        # Build batch-one outputs, validate references and causal calibration before measuring.
        for name,case in cases.items():
            predictions=[]
            for k,S in enumerate(streams):
                query=Reference(e,S,case['ref']);routes=[]
                def checked_query(x,t):
                    pred=query(x,t);routes.append(query.last_route);return pred
                pred,half,_=execute(S,e,case['ref'],case['cal'] or dict(qscale=1.,gscale=1.),case['reuse'],checked_query)
                predictions.append(pred)
                reference=e.reference_out(S,base['reference']) if name in ['reference','reuse'] else None
                if name!='reuse':
                    expected=reference['yhat'] if name=='reference' else S.preds[name]
                    err=float(np.max(np.abs(pred-expected)));assert err<1e-4,(name,err)
                    if name=='reference' and spec['family']!='static':
                        view=S if spec['family']=='cascade' else __import__('historical_nonlinear_features').legacy_view(S,e.old.meta['legacy_cascade'])
                        phi=view.Fold if spec['family']=='cascade' else view.F
                        w=e.old.arr['w_casc'] if spec['family']=='cascade' else np.array(e.old.meta['legacy_cascade']['w'])
                        expected_routes=np.where(phi@w>spec['tau'],e.old.R[-1],'small').tolist()
                        assert routes==expected_routes
                else:
                    source=np.full(S.n,-1,int);flags=np.zeros(S.n,bool);last=-1;rebuilt=np.empty_like(pred)
                    direct=Reference(e,S,spec)
                    for i,t in enumerate(S.orig):
                        age=S.H if last<0 else int(t-S.orig[last])
                        if last<0 or i%c['period']==0 or age>=S.H:
                            last=i;cache=direct(S.X[i],t);rebuilt[i]=cache;flags[i]=True
                        else:
                            h=np.arange(S.H);keep=h<S.H-age;shift=c['correction']*(S.X[i,-1]-cache[age-1])
                            rebuilt[i,keep]=cache[h[keep]+age]+shift
                            m=min(S.season,S.X.shape[1]);ss=S.X[i,-m+(h%m)]
                            rebuilt[i,~keep]=ss[~keep] if c['tail']=='seasonal' else cache[-1]+shift
                            if c['tail']=='anchored':rebuilt[i,~keep]+=ss[~keep]-ss[S.H-age-1]
                        source[i]=last
                    assert np.array_equal(pred,rebuilt)
                    mapping={int(t):i for i,t in enumerate(S.orig)}
                    replay,replayhalf,_=execute(S,e,spec,c,c,lambda x,t:reference['yhat'][mapping[int(t)]])
                    tag=f"{c['tail']}|k{c['period']}_g{c['correction']:g}_stream{k}"
                    assert np.array_equal(replay,old_arrays[tag+'|pred'])
                    assert np.array_equal(source,old_arrays[tag+'|source']) and np.array_equal(flags,old_arrays[tag+'|refresh'])
                    offline=sim.calibrate(S,replay,'0','qt',dict(q0=e.old.arr['q0']*c['qscale'],gamma=e.old.sel['qt_gamma']*c['gscale']),e.U)
                    assert np.max(np.abs(replayhalf-offline['half']))<1e-10
                    err=float(np.max(np.abs(pred-replay)));assert err<1e-4
                checks.append(dict(method=name,stream=k,batch_one_max_abs=err))
            if case['cal'] is None:
                options=[]
                for q in [1.,1.25,1.5]:
                    for g in [.5,1.,2.]:
                        ms=[]
                        for S,pred in zip(streams,predictions):
                            half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*q,gamma=e.old.sel['qt_gamma']*g),e.U)['half']
                            ms.append(metrics(S,pred,half))
                        options.append(dict(qscale=q,gscale=g,**{key:float(np.mean([m[key] for m in ms])) for key in ms[0]}))
                feasible=[r for r in options if r['coverage']>=.88];case['cal']=min(feasible or options,key=lambda r:r['iscore'])
            ms=[]
            for k,S in enumerate(streams):
                pred,half,_=execute(S,e,case['ref'],case['cal'],case['reuse'])
                assert np.array_equal(pred,predictions[k])
                offline=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*case['cal']['qscale'],gamma=e.old.sel['qt_gamma']*case['cal']['gscale']),e.U)['half']
                error=float(np.max(np.abs(half-offline)));assert error<1e-10
                hs=np.arange(S.H);lags=(hs+S.stride)//S.stride
                for i in range(S.n):
                    js=i-lags;ok=js>=0
                    assert np.array_equal(S.Y[js[ok],hs[ok]],S.X[i,-(lags[ok]*S.stride-hs[ok])])
                arrays[f'{name}|stream{k}|pred']=pred;arrays[f'{name}|stream{k}|half']=half
                ms.append(metrics(S,pred,half));checks.append(dict(method=name,stream=k,qt_max_abs=error))
            quality[name]={key:float(np.mean([m[key] for m in ms])) for key in ms[0]}
        rng=np.random.default_rng(92017)
        for k,S in enumerate(streams):
            for name,case in cases.items():execute(S,e,case['ref'],case['cal'],case['reuse'])
            for rep in range(5):
                for order,name in enumerate(rng.permutation(list(cases))):
                    case=cases[name];pred,half,elapsed=execute(S,e,case['ref'],case['cal'],case['reuse'])
                    assert np.array_equal(pred,arrays[f'{name}|stream{k}|pred']) and np.array_equal(half,arrays[f'{name}|stream{k}|half'])
                    raw.append(dict(method=name,stream=k,rep=rep,order=order,n=S.n,total_us=elapsed,us_per_origin=elapsed/S.n))
    frame=pd.DataFrame(raw)
    for name,m in quality.items():
        m['c_total']=float(frame[frame.method==name].groupby('stream').us_per_origin.median().mean())
        m['violation']=max(G.compare(m,d['full_reference']),G.compare(m,quality['reference']))
        m['feasible']=m['violation']<=1e-12
    frame.to_csv(p.with_suffix('.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays)
    result=dict(args=vars(a),methods=cases,quality=quality,checks=checks,source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),
        screen_sha256=G.sha(src),input_sha256=d['input_sha256'],output_sha256={p.with_suffix(ext).name:G.sha(p.with_suffix(ext)) for ext in ['.csv','.npz']},
        environment=dict(platform=platform.platform(),processor=platform.processor(),torch=torch.__version__,threads=torch.get_num_threads(),pid=os.getpid(),load_average=os.getloadavg()),
        scope='Validation-only host streaming computation; fixed periodic zero-audit reuse, no adaptive-audit or test-gate claim')
    p.write_text(json.dumps(result,indent=2)+'\n');print('TIMED',a.dataset,a.horizon,a.seed,{n:round(m['c_total'],2) for n,m in quality.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);run(p.parse_args())
