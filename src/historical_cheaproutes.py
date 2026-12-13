"""Cheaper causal routes and a three-feature router, with measured operation costs."""
import copy
import numpy as np
import ops
import sim
from prep import FULL
from bench import timeit_wall,timeit_cpu

def persistence(x,H,season):
    return np.full(H,x[-1])

def seasonal(x,H,season):
    m=min(season,len(x))
    return x[-m:][np.arange(H)%m].copy()

def raw_features(x,season):
    sig=np.abs(np.diff(x[-49:])).mean()+1e-3
    return np.array([1.,abs(x[-1]-x[-2])/sig,abs(x[-1]-x[-min(season,len(x))])/sig]),sig

def prepare(streams,R,names,depth,U,arr,ledger):
    """Fit only on validation-A; return an augmentation for later validation/test streams."""
    arr=copy.deepcopy(arr);U=U.copy();depth=depth.copy()
    raw=[np.stack([raw_features(x,s.season)[0] for x in s.X]) for s in streams]
    fa=np.concatenate([f[:len(f)//2] for f in raw]);mu=fa.mean(0);sd=fa.std(0)+1e-8
    mu[0]=0.;sd[0]=1.
    def features(x,season):
        f,sig=raw_features(x,season);return (f-mu)/sd,sig
    def augment(S):
        F=[];sigs=[]
        for x in S.X:
            f,sig=features(x,S.season);F.append(f);sigs.append(sig)
        S.F=np.array(F);S.Fraw=S.F.copy()
        assert np.allclose(S.sig,sigs,rtol=0,atol=1e-10)
        for name,fn in [('persistence',persistence),('seasonal',seasonal)]:
            S.preds[name]=np.stack([fn(x,S.H,S.season) for x in S.X])
            S.loss[name]=np.abs(S.Y-S.preds[name]).mean(1)/S.scale
        return S
    for s in streams:augment(s)
    A=np.concatenate([s.F[:s.n//2] for s in streams])
    timer=timeit_wall if ledger=='wall' else timeit_cpu
    x=streams[0].X[0];H=streams[0].H;period=streams[0].season
    newcosts={}
    for op,fn in [('features',lambda:features(x,period)),
                  ('route_depth-1',lambda:persistence(x,H,period)),
                  ('route_depth-2',lambda:seasonal(x,H,period))]:
        med,cv=timer(fn,2000,reps=5);U[op]=med;newcosts[op]=dict(us=med,cv=cv)
    depth.update(persistence=-1,seasonal=-2)
    R=sorted(['persistence','seasonal',*R[:-1]],key=lambda r:sim.route_cost(U,r,depth))+[FULL]
    names=list(dict.fromkeys(names+['persistence','seasonal']))
    W=[]
    for r in R[:-1]:
        gap=np.concatenate([(s.loss[r]-s.loss[FULL])[:s.n//2] for s in streams])
        w,P=ops.ridge(A,gap,lam=1.);W.append(w)
    arr['W0']=np.array(W);arr['P0']=P
    loss_small=np.concatenate([s.loss['small'][:s.n//2] for s in streams])
    arr['w_casc']=ops.ridge(A,loss_small,lam=1.)[0]
    phi=streams[0].F[0];order=list(range(len(R)-1))
    for op,fn in [('router_decide',lambda:ops.router_decide(phi,arr['W0'],.01,order)),
                  ('rls_update',lambda:ops.rls_update(arr['W0'][0],P,phi,.01,.995)),
                  ('cascade_decide',lambda:ops.cascade_decide(phi,arr['w_casc'],.01))]:
        med,cv=timer(fn,2000,reps=5);U[op]=med;newcosts[op]=dict(us=med,cv=cv)
    metadata=dict(routes=R,feature_mean=mu.tolist(),feature_sd=sd.tolist(),
        W0=arr['W0'].tolist(),P0=arr['P0'].tolist(),cascade_weights=arr['w_casc'].tolist(),
        measured_operations=newcosts,
        scope='New operations measured at batch 1; unchanged neural-route costs use the designated existing measured ledger')
    return R,names,depth,U,arr,augment,metadata
