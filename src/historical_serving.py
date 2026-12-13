"""FGCS systems measurements (protocols/historical_serving.md): post-freeze host measurements only.

S1 per-origin latency, S2 multi-process scaling, S3 micro-batched gateway, S4 per-tenant memory,
S5 reference-cost transfer to Chronos-Bolt-small with the frozen decisions. No selection, threshold,
calibration or quality number is changed; every execution starts from the frozen selections.
Usage: python historical_serving.py {s1,s2,s3,s5} [--cells ...]  |  python historical_serving.py all
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,platform,tracemalloc,resource,sys
from pathlib import Path
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import historical_guard as G
import historical_reference as R
import historical_reuse_adaptive as A
import historical_reuse_adaptive_eval as E
import historical_reuse_bounded as B
import historical_reuse_bounded_controls as M
import historical_reuse_bounded_eval as BE
import historical_reuse_runtime as V
from historical_cheaproutes import seasonal,persistence,raw_features
from historical_nonlinear_features import causal_features
from prep import mask_of

OUT=G.ROOT/'historical_serving'
PLAN=Path(__file__).parents[1]/'protocols/historical_serving.md'
CELLS=[(ds,H) for ds in ['ETTh1','ETTm1','Electricity','Weather'] for H in [24,96]]
STATIC=['reference','persistence','seasonal','small','full']
NAMES=STATIC+['periodic','p0','p0.05','unbounded_p0.05']+['matched_'+n for n in STATIC]+['legacy_p0.05','legacy_periodic']
CORE=['comparator','full','periodic','p0','p0.05']

def env():
    return dict(platform=platform.platform(),machine=platform.machine(),torch=torch.__version__,threads=torch.get_num_threads(),
        cpu=os.cpu_count(),load_average=os.getloadavg(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))

def provenance():
    return dict(source_sha256=G.sha(__file__),protocol_sha256=G.sha(PLAN),freeze_sha256=G.sha(BE.FREEZE))

# ---------------------------------------------------------------- frozen cell loading
class Cell:
    """The frozen bounded-study cell exactly as historical_reuse_bounded_eval executes it (16 cases)."""
    def __init__(self,ds,H,seed=0):
        a=argparse.Namespace(dataset=ds,horizon=H,seed=seed);self.a=a
        f=json.loads(BE.FREEZE.read_text());assert len(f['selections'])==24
        sel=B.path(a);mp=M.path(a)
        assert f['selections'][str(sel)]==G.sha(sel) and f['controls'][str(mp)]==G.sha(mp),'frozen selection hash mismatch'
        d=json.loads(sel.read_text());md=json.loads(mp.read_text());old=json.loads(B.prior(a).read_text());self.d=d
        self.e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);self.streams=self.e.streams('test')
        cases={n:d['cases'][n] for n in STATIC}
        for n in ['periodic','p0','p0.05','unbounded_p0.05']:cases[n]=d['selected'][n]['case']
        for n in STATIC:cases['matched_'+n]=md['cases']['matched_'+n]
        for n in ['p0.05','periodic']:cases['legacy_'+n]=old['selected'][n]['case']
        assert list(cases)==NAMES
        self.archive=np.load(G.stem(a,BE.OUT).with_suffix('.npz'))
        self.archive_json=json.loads(G.stem(a,BE.OUT).with_suffix('.json').read_text())
        assert self.archive_json['selection_sha256']==G.sha(sel) and self.archive_json['cases']==json.loads(json.dumps(cases))
        self.comparator=self.archive_json['nonreuse_choice'];cases['comparator']=cases[self.comparator]
        self.cases=cases;self.tail=d['tail'];self.fit=d['fit']
    def arch(self,n):return self.comparator if n=='comparator' else n
    def seed(self,k):return A.seed_for(self.a,k,1)

def make_control(S,e,case,tail,fit,rngseed,query):
    """Controller objects exactly as B.execute / A.execute build them; returns (query, control, reuse_spec)."""
    kind=case['kind']
    if kind=='bounded':c=B.Bounded(S.H,S.season,S.scale,query,tail,fit,case['policy'],rngseed,cap_raw=case['cap']*S.stride);return c,c,None
    if kind=='age_periodic':c=B.AgePeriodic(S.H,S.season,query,tail,case['cap']*S.stride);return c,c,None
    if kind=='adaptive':c=A.Controller(S.H,S.season,S.scale,query,tail,fit,case['policy'],rngseed);return c,c,None
    if kind=='periodic':return query,None,dict(tail,period=case['period'])
    assert kind=='static';return query,None,None

def cls_of(online,control):
    """0 reuse without a reference call, 1 foreground refresh, 2 reuse with a paid audit call."""
    if control is not None:return 1 if control.last_choice else (2 if control.last_audited else 0)
    return 1 if online.fresh else 0

def timed_execute(S,e,case,tail,fit,rngseed):
    """A.execute with per-origin perf_counter_ns timing around exactly the measured online step."""
    query,control,reuse_spec=make_control(S,e,case,tail,fit,rngseed,V.Reference(e,S,case['ref']))
    cal=case['cal'] or dict(qscale=1.,gscale=1.)
    online=V.Online(S.H,S.stride,S.season,e.old.arr['q0']*cal['qscale'],e.old.sel['qt_gamma']*cal['gscale'],query,reuse_spec)
    pred=np.empty((S.n,S.H));half=np.empty_like(pred);lat=np.empty(S.n,np.int64);cls=np.empty(S.n,np.int8)
    clock=time.perf_counter_ns
    for i,t in enumerate(S.orig):
        t0=clock();pred[i],half[i]=online.step(S.X[i],t);lat[i]=clock()-t0
        cls[i]=cls_of(online,control)
    return pred,half,lat,cls,control

def qstats(us):
    return dict(mean=float(us.mean()),p50=float(np.percentile(us,50)),p95=float(np.percentile(us,95)),p99=float(np.percentile(us,99)),
        p999=float(np.percentile(us,99.9)),max=float(us.max()))

# ---------------------------------------------------------------- S1
def s1_cell(ds,H,seed):
    torch.set_num_threads(1);c=Cell(ds,H,seed);rows=[];rng=np.random.default_rng([97017,seed,H,CELLS.index((ds,H))])
    with torch.inference_mode():
        for k,S in enumerate(c.streams):
            for n in NAMES:timed_execute(S,c.e,c.cases[n],c.tail,c.fit,c.seed(k))  # warm-up
            for sweep in range(3):
                for order,n in enumerate(rng.permutation(NAMES)):
                    pred,half,lat,cls,control=timed_execute(S,c.e,c.cases[n],c.tail,c.fit,c.seed(k))
                    ok=np.array_equal(pred,c.archive[f'{c.arch(n)}|stream{k}|pred']) and np.array_equal(half,c.archive[f'{c.arch(n)}|stream{k}|half'])
                    if not ok:raise AssertionError(f'S1 archived-output mismatch {ds} {H} {seed} {n} stream{k}')
                    us=lat/1000.;row=dict(dataset=ds,H=H,seed=seed,stream=k,method=n,sweep=sweep,order=order,n=S.n,**qstats(us))
                    for code,label in [(0,'reuse'),(1,'refresh'),(2,'audit')]:
                        m=cls==code;row[f'frac_{label}']=float(m.mean());row[f'mean_{label}']=float(us[m].mean()) if m.any() else np.nan
                    row['comparator']=c.comparator;rows.append(row)
    arch={n:c.archive_json['quality'][n]['c_total'] for n in NAMES};arch['comparator_name']=c.comparator
    return rows,arch

def run_s1(cells,seeds=(0,1,2)):
    OUT.mkdir(exist_ok=True);rows=[];arch={}
    for ds,H in cells:
        for s in seeds:
            t=time.time();r,a=s1_cell(ds,H,s);rows+=r;arch[f'{ds}_H{H}_s{s}']=a
            print('S1',ds,H,s,round(time.time()-t,1),'s',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'s1_latency.csv',index=False)
    (OUT/'s1_latency.json').write_text(json.dumps(dict(archived_c_total=arch,environment=env(),**provenance(),
        output_sha256=G.sha(OUT/'s1_latency.csv')),indent=2)+'\n')

# ---------------------------------------------------------------- S2
def s2_worker(ds,H,conn):
    torch.set_num_threads(1);c=Cell(ds,H,0)
    with torch.inference_mode():
        for n in CORE:
            for k,S in enumerate(c.streams):timed_execute(S,c.e,c.cases[n],c.tail,c.fit,c.seed(k))
        conn.send('ready')
        while True:
            msg=conn.recv()
            if msg is None:break
            n,start=msg
            while time.time()<start:pass
            t0=time.time();lats=[];count=0
            for k,S in enumerate(c.streams):
                pred,half,lat,cls,_=timed_execute(S,c.e,c.cases[n],c.tail,c.fit,c.seed(k))
                assert np.array_equal(pred,c.archive[f'{c.arch(n)}|stream{k}|pred'])
                lats.append(lat);count+=S.n
            t1=time.time();us=np.concatenate(lats)/1000.
            conn.send(dict(start=start,t0=t0,t1=t1,n=count,p50=float(np.percentile(us,50)),p99=float(np.percentile(us,99)),mean=float(us.mean()),
                maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    conn.close()

def run_s2(cells,workers=(1,2,4,6,8,12,16)):
    OUT.mkdir(exist_ok=True);rows=[];ctx=mp.get_context('spawn')
    for ds,H in cells:
        W=max(workers);pipes=[];procs=[]
        for _ in range(W):
            a,b=ctx.Pipe();p=ctx.Process(target=s2_worker,args=(ds,H,b),daemon=True);p.start();pipes.append(a);procs.append(p)
        for a in pipes:assert a.recv()=='ready'
        rng=np.random.default_rng([97018,CELLS.index((ds,H))]);jobs=[(n,w,r) for r in range(3) for n in CORE for w in workers]
        for idx in rng.permutation(len(jobs)):
            n,w,r=jobs[idx];start=time.time()+.3
            for a in pipes[:w]:a.send((n,start))
            res=[a.recv() for a in pipes[:w]];end=max(x['t1'] for x in res);total=sum(x['n'] for x in res)
            rows.append(dict(dataset=ds,H=H,method=n,workers=w,rep=r,origins=total,makespan_s=end-start,throughput=total/(end-start),
                late_start_ms=1000*max(x['t0']-start for x in res),p50_us=float(np.median([x['p50'] for x in res])),
                p99_us=float(np.max([x['p99'] for x in res])),mean_us=float(np.mean([x['mean'] for x in res])),
                maxrss_mb=float(np.max([x['maxrss'] for x in res]))/2**20,load1=os.getloadavg()[0]))
        for a in pipes:a.send(None)
        for p in procs:p.join()
        print('S2',ds,H,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'s2_scaling.csv',index=False)
    (OUT/'s2_scaling.json').write_text(json.dumps(dict(environment=env(),**provenance(),output_sha256=G.sha(OUT/'s2_scaling.csv')),indent=2)+'\n')

# ---------------------------------------------------------------- S3/S4/S5 gateway
class BatchReference:
    """Batched counterpart of historical_reuse_runtime.Reference (same per-row arithmetic, one model call per batch)."""
    def __init__(self,e,S,spec):
        self.one=V.Reference(e,S,spec);self.spec=spec;self.S=S;self.e=e
    def model(self,X,name):
        xb=torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32))
        model=self.e.old.small if name=='small' else self.e.old.big
        return model(xb,None if name=='small' else mask_of(name)).numpy().astype(float)
    def route(self,X,name):
        if name=='persistence':return np.stack([persistence(x,self.S.H,self.S.season) for x in X])
        if name=='seasonal':return np.stack([seasonal(x,self.S.H,self.S.season) for x in X])
        return self.model(X,name)
    def __call__(self,X,ts):
        spec=self.spec;r=self.one
        if spec['family']=='static':return self.route(X,spec['route'])
        esc=np.empty(len(X),bool)
        for j,(x,t) in enumerate(zip(X,ts)):
            if spec['family']=='legacy_cascade':phi=(raw_features(x,self.S.season)[0]-r.lmu)/r.lsd;w=r.lw
            else:
                h=(causal_features(x,self.S.season,t)[0]-r.mu)/r.sd
                for i,(w,b) in enumerate(r.layers):
                    h=h@w+b
                    if i<2:h=np.tanh(h)
                phi=np.r_[1.,h*r.ys+r.ym];w=self.e.old.arr['w_casc']
            esc[j]=float(phi@w)>spec['tau']
        out=self.route(X,'small')
        if esc.any():out[esc]=self.route(X[esc],self.e.old.R[-1])
        return out

class Tenant:
    """One stream's online state, split at the reference call so a gateway can batch calls across tenants.
    pre()/post() reproduce V.Online.step + A.Controller.__call__ (+ B.Bounded cap, B.AgePeriodic)
    statement for statement; the K=1 gateway run is checked bit for bit against the unsplit execution."""
    def __init__(self,S,e,case,tail,fit,rngseed):
        self.S=S;cal=case['cal'] or dict(qscale=1.,gscale=1.)
        _,self.c,reuse_spec=make_control(S,e,case,tail,fit,rngseed,None);self.kind=case['kind']
        self.o=V.Online(S.H,S.stride,S.season,e.old.arr['q0']*cal['qscale'],e.old.sel['qt_gamma']*cal['gscale'],None,reuse_spec)
        self.k=0
    def pre(self):
        S=self.S;x=S.X[self.k];t=S.orig[self.k];o=self.o
        i=o.i;js=i-o.lags;ok=js>=0;hs=o.h[ok];jj=js[ok]%o.size
        if len(hs):
            truth=x[-o.delta[ok]]
            errors=(np.abs(truth-o.yhist[jj,hs])>o.hhist[jj,hs]).astype(float)
            o.qt.update(hs,errors)
        age=o.H if o.last_t is None else int(t-o.last_t)
        cs=o.spec
        o.fresh=cs is None or o.cached is None or i%cs['period']==0 or age>=o.H
        self.need=False
        if o.fresh:
            if self.c is None:self.need=True
            else:self.need=self._cpre(x,t)
        self.x=x;self.t=t;self.age=age
        return self.need
    def _cpre(self,x,t):
        s=self.c
        if self.kind=='age_periodic':
            age=s.H if s.origin is None else int(t-s.origin)
            fresh=s.cache is None or age>=min(s.cap_raw,s.H);self.cstate=(t,fresh,age);return fresh
        eps=s.spec['epsilon']
        if self.kind=='bounded':
            force=s.cap_raw is not None and s.origin is not None and t-s.origin>=s.cap_raw
            if force:s.forced+=1;eps=-float('inf')
        t=int(t)
        while s.pending and s.pending[0][0]+s.H<=t:
            origin,index,phi,cached,ref=s.pending.popleft();age=t-origin
            assert s.H<=age<=len(x)
            truth=x[-age:None if age==s.H else s.H-age]
            gap=float((np.abs(cached-truth).mean()-np.abs(ref-truth).mean())/s.scale)
            s.w,s.P=A.ops.rls_update(s.w,s.P,phi,gap,.995);s.updates+=1
        coin=float(s.rng.random());age=s.H if s.origin is None else t-s.origin
        eligible=s.cache is not None and 0<age<s.H
        cached=None;phi=None
        if eligible:
            cached=A.proposal(x,s.cache,age,s.H,s.season,s.tail)
            phi=(A.features(x,s.cache,age,s.H,s.scale)-s.mu)/s.sd
            score=float(phi@s.w);reuse=eps is None or score<=eps
        else:reuse=False
        audited=eligible and coin<s.spec['p']
        self.cstate=(t,reuse,audited,cached,phi)
        return (not reuse) or audited
    def _cpost(self,ref):
        s=self.c
        if self.kind=='age_periodic':
            t,fresh,age=self.cstate
            if fresh:s.cache=ref.copy();s.origin=int(t);s.queries+=1
            pred=s.cache.copy() if fresh else A.proposal(self.x,s.cache,age,s.H,s.season,s.tail)
            s.last_choice=int(fresh);return pred
        t,reuse,audited,cached,phi=self.cstate
        if ref is not None:s.queries+=1
        if reuse:pred=cached
        else:pred=ref;s.cache=ref.copy();s.origin=t
        if audited:
            s.pending.append((t,s.i,phi.copy(),cached.copy(),ref.copy()));s.audits+=1
            s.max_pending=max(s.max_pending,len(s.pending))
        s.last_choice=int(not reuse);s.last_audited=bool(audited);s.i+=1
        return pred
    def post(self,ref):
        o=self.o;x=self.x;t=self.t
        if o.fresh:
            pred=ref if self.c is None else self._cpost(ref)
            if self.c is None and o.spec is not None:o.cached=pred.copy();o.last_t=int(t);o.last_i=o.i
        else:
            c=o.spec;age=self.age
            keep=o.H-age;shift=c['correction']*(x[-1]-o.cached[age-1]);pred=np.empty(o.H)
            pred[:keep]=o.cached[age:]+shift
            if c['tail']=='hold':pred[keep:]=o.cached[-1]+shift
            else:
                s=seasonal(x,o.H,o.season)
                pred[keep:]=s[keep:] if c['tail']=='seasonal' else o.cached[-1]+shift+s[keep:]-s[keep-1]
        sig=A.ops.scale_one(x);half,_=o.qt.issue(sig)
        slot=o.i%o.size;o.yhist[slot]=pred;o.hhist[slot]=half;o.i+=1;self.k+=1
        return pred,half
    def state_bytes(self):
        o=self.o;b=o.yhist.nbytes+o.hhist.nbytes+o.qt.q.nbytes+np.asarray(o.qt.eta).nbytes
        if o.cached is not None:b+=o.cached.nbytes
        if self.c is not None:
            s=self.c;H=s.H;b+=(H if s.cache is not None else 0)*8
            if self.kind!='age_periodic':b+=s.w.nbytes+s.P.nbytes+s.mu.nbytes+s.sd.nbytes+s.max_pending*(4+2*H)*8
        return b

def windows(c,K,L):
    out=[]
    for j in range(K):
        S=c.streams[j%len(c.streams)];off=int(round(j*(S.n-L)/max(K-1,1)));out.append((j%len(c.streams),off,R.sub(S,off,off+L)))
    return out

def gateway(c,name,K,L,heavy=None,record=False):
    """Serve K lockstep tenants; returns per-tick ns, per-tick compact-ref ns, per-tick heavy ns, batch sizes, outputs."""
    case=c.cases[name];wins=windows(c,K,L)
    tenants=[Tenant(W,c.e,case,c.tail,c.fit,[97019,c.a.seed,c.a.horizon,j]) for j,(_,_,W) in enumerate(wins)]
    ref=BatchReference(c.e,wins[0][2],case['ref']);clock=time.perf_counter_ns
    tick=np.empty(L,np.int64);refns=np.zeros(L,np.int64);heavyns=np.zeros(L,np.int64);bs=np.zeros(L,np.int32)
    preds=np.empty((K,L,wins[0][2].H)) if record else None;dec=np.empty((K,L),np.int8) if record else None
    for step in range(L):
        t0=clock();need=[j for j,tn in enumerate(tenants) if tn.pre()];out={}
        if need:
            X=np.stack([tenants[j].x for j in need]);ts=[tenants[j].t for j in need]
            r0=clock();Y=ref(X,ts);r1=clock();refns[step]=r1-r0
            if heavy is not None:
                heavy(torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32)));heavyns[step]=clock()-r1
            out=dict(zip(need,Y))
        for j,tn in enumerate(tenants):
            p,h=tn.post(out.get(j))
            if record:preds[j,step]=p;dec[j,step]=cls_of(tn.o,tn.c)
        tick[step]=clock()-t0;bs[step]=len(need)
    return dict(tick=tick,refns=refns,heavyns=heavyns,bs=bs,preds=preds,dec=dec,tenants=tenants,wins=wins)

def single_run(c,name,j,W):
    case=c.cases[name];pred,half,lat,cls,_=timed_execute_seeded(W,c,case,[97019,c.a.seed,c.a.horizon,j]);return pred,half,cls

def timed_execute_seeded(W,c,case,rngseed):return timed_execute(W,c.e,case,c.tail,c.fit,rngseed)

def run_s3(cells,Ks=(1,4,16,64),L=512):
    OUT.mkdir(exist_ok=True);rows=[];checks=[];mem=[]
    for ds,H in cells:
        torch.set_num_threads(1);c=Cell(ds,H,0)
        with torch.inference_mode():
            for name in CORE:
                for K in Ks:
                    g=gateway(c,name,K,L,record=True)  # warm-up + equivalence record
                    for j,(k,off,W) in enumerate(g['wins']):
                        if K>4 and j%(K//4):continue  # check a quarter of the tenants at large K
                        pred,half,cls=single_run(c,name,j,W)
                        if K==1:
                            tn=g['tenants'][0]
                            assert np.array_equal(g['preds'][0],pred),f'S3 K=1 mismatch {ds} {H} {name}'
                        checks.append(dict(dataset=ds,H=H,method=name,K=K,tenant=j,stream=k,offset=off,max_abs=float(np.max(np.abs(g['preds'][j]-pred))),
                            decision_mismatch=int((g['dec'][j]!=cls).sum()),origins=L))
                    sb=[t.state_bytes() for t in g['tenants']]
                    mem.append(dict(dataset=ds,H=H,method=name,K=K,state_bytes_mean=float(np.mean(sb)),state_bytes_max=int(np.max(sb)),
                        max_pending=int(max(getattr(t.c,'max_pending',0) for t in g['tenants']))))
                    for rep in range(3):
                        g=gateway(c,name,K,L);us=g['tick']/1000.
                        rows.append(dict(dataset=ds,H=H,method=name,comparator=c.comparator,K=K,rep=rep,ticks=L,origins=K*L,seconds=float(g['tick'].sum()/1e9),
                            throughput=K*L/(g['tick'].sum()/1e9),us_per_origin=float(g['tick'].sum()/1000/(K*L)),tick_p50_us=float(np.percentile(us,50)),
                            tick_p99_us=float(np.percentile(us,99)),ref_us_per_origin=float(g['refns'].sum()/1000/(K*L)),
                            batch_mean=float(g['bs'].mean()),batch_zero_frac=float((g['bs']==0).mean()),calls=int((g['bs']>0).sum()),load1=os.getloadavg()[0]))
                # S4 tracemalloc pass at the largest K (untimed)
                Kmax=max(Ks);tracemalloc.start();base=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
                g=gateway(c,name,Kmax,L);cur,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                mem.append(dict(dataset=ds,H=H,method=name,K=Kmax,tracemalloc_peak_per_tenant=(peak-base)/Kmax,tracemalloc_current_per_tenant=(cur-base)/Kmax))
        params=sum(p.numel()*p.element_size() for m in [c.e.old.small,c.e.old.big] for p in m.parameters())
        mem.append(dict(dataset=ds,H=H,method='model_weights_shared',K=0,state_bytes_mean=float(params)))
        print('S3',ds,H,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'s3_gateway.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'s3_checks.csv',index=False)
        pd.DataFrame(mem).to_csv(OUT/'s4_memory.csv',index=False)
    (OUT/'s3_gateway.json').write_text(json.dumps(dict(environment=env(),**provenance(),
        output_sha256={f:G.sha(OUT/f) for f in ['s3_gateway.csv','s3_checks.csv','s4_memory.csv']}),indent=2)+'\n')

def run_s5(cells,Ks=(1,8,32),L=256):
    from models import ChronosBackbone
    OUT.mkdir(exist_ok=True);rows=[];names=['reference','periodic','p0','p0.05']  # protocol S5
    for ds,H in cells:
        torch.set_num_threads(1);c=Cell(ds,H,0)
        spec=c.cases['reference']['ref']
        if spec['family']=='static' and spec['route'] in ['persistence','seasonal']:print('S5 skip',ds,H,'(non-neural reference)');continue
        chronos=ChronosBackbone(H)
        with torch.inference_mode():
            heavy=lambda xb:chronos(xb,None)
            for name in names:
                for K in Ks:
                    gateway(c,name,K,min(L,32),heavy=heavy)  # warm-up
                    for rep in range(2):
                        g=gateway(c,name,K,L,heavy=heavy);cost=(g['tick']-g['refns']).sum()/1000.
                        rows.append(dict(dataset=ds,H=H,method=name,K=K,rep=rep,origins=K*L,us_per_origin=float(cost/(K*L)),
                            chronos_us_per_origin=float(g['heavyns'].sum()/1000/(K*L)),compact_ref_us_per_origin=float(g['refns'].sum()/1000/(K*L)),
                            tick_p50_ms=float(np.percentile((g['tick']-g['refns'])/1e6,50)),tick_p99_ms=float(np.percentile((g['tick']-g['refns'])/1e6,99)),
                            batch_mean=float(g['bs'].mean()),calls=int((g['bs']>0).sum()),load1=os.getloadavg()[0]))
                print('S5',ds,H,name,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'s5_heavy.csv',index=False)
    (OUT/'s5_heavy.json').write_text(json.dumps(dict(environment=env(),**provenance(),output_sha256=G.sha(OUT/'s5_heavy.csv'),
        chronos='amazon/chronos-bolt-small, full encoder depth, median quantile, output discarded'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['s1','s2','s3','s5','all']);p.add_argument('--cells',nargs='*')
    p.add_argument('--quick',action='store_true')
    a=p.parse_args();cells=CELLS if not a.cells else [(x.split(':')[0],int(x.split(':')[1])) for x in a.cells]
    if a.quick:OUT=G.ROOT/'historical_serving_quick'
    if a.stage in ['s1','all']:run_s1(cells,(0,) if a.quick else (0,1,2))
    if a.stage in ['s3','all']:run_s3(cells,(1,4) if a.quick else (1,4,16,64),64 if a.quick else 512)
    if a.stage in ['s2','all']:run_s2(cells,(1,2) if a.quick else (1,2,4,6,8,12,16))
    if a.stage in ['s5','all']:run_s5(cells,(1,8) if a.quick else (1,8,32),16 if a.quick else 256)
