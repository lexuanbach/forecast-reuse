"""Nonlinear offline gap features with a paid, causal RLS maintenance adapter."""
import copy
import numpy as np
import torch
from torch import nn
import ops
from prep import FULL
from bench import timeit_wall,timeit_cpu
from historical_cheaproutes import prepare as cheap_prepare,raw_features

def causal_features(x,season,t):
    base,sig=ops.features_one(x,season,t)
    cheap,_=raw_features(x,season)
    return np.r_[base,cheap[1:]],sig

def legacy_view(S,meta):
    L=copy.copy(S);mu=np.array(meta['mu']);sd=np.array(meta['sd'])
    L.F=np.stack([(raw_features(x,S.season)[0]-mu)/sd for x in S.X])
    return L

def prepare(streams,R,names,depth,U,arr,ledger):
    R,names,depth,U,arr,cheap_augment,old=cheap_prepare(streams,R,names,depth,U,arr,ledger)
    legacy=dict(mu=old['feature_mean'],sd=old['feature_sd'],w=arr['w_casc'].tolist(),U=U.copy())
    raw=[np.stack([causal_features(x,S.season,t)[0] for x,t in zip(S.X,S.orig)]) for S in streams]
    X=np.concatenate([z[:S.n//2] for z,S in zip(raw,streams)])
    Y=np.concatenate([np.stack([S.loss[r]-S.loss[FULL] for r in R[:-1]],1)[:S.n//2] for S in streams])
    lengths=[S.n//2 for S in streams];train=[];valid=[];offset=0
    for n in lengths:
        split=int(.8*n);train.extend(range(offset,offset+split));valid.extend(range(offset+split,offset+n));offset+=n
    mu=X.mean(0);sd=X.std(0)+1e-5;mu[0]=0.;sd[0]=1.
    ym=Y.mean(0);ys=Y.std(0)+1e-3
    A=torch.tensor((X-mu)/sd,dtype=torch.float32);B=torch.tensor((Y-ym)/ys,dtype=torch.float32)
    def init():
        torch.manual_seed(8391)
        return nn.Sequential(nn.Linear(9,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,len(R)-1))
    def epoch(m,opt,indices,g):
        for ix in torch.tensor(indices)[torch.randperm(len(indices),generator=g)].split(128):
            loss=torch.nn.functional.smooth_l1_loss(m(A[ix]),B[ix],beta=.5)
            opt.zero_grad();loss.backward();opt.step()
    m=init();opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(8391)
    best=float('inf');chosen=1;bad=0;history=[]
    for ep in range(100):
        epoch(m,opt,train,g)
        with torch.no_grad():score=float(torch.nn.functional.smooth_l1_loss(m(A[valid]),B[valid],beta=.5))
        history.append(score)
        if score<best-1e-5:best=score;chosen=ep+1;bad=0
        else:bad+=1
        if bad>=10:break
    m=init();opt=torch.optim.Adam(m.parameters(),lr=.003);g=torch.Generator().manual_seed(8391)
    for ep in range(chosen):epoch(m,opt,list(range(len(A))),g)
    layers=[(q.weight.detach().numpy().astype(float).T,q.bias.detach().numpy().astype(float)) for q in [m[0],m[2],m[4]]]
    def network(raw):
        h=(raw-mu)/sd
        for i,(w,b) in enumerate(layers):
            h=h@w+b
            if i<2:h=np.tanh(h)
        return h*ys+ym
    with torch.no_grad():reference=m(A).numpy()*ys+ym
    assert np.allclose(network(X),reference,rtol=1e-5,atol=1e-5)
    def features(x,season,t):
        f,sig=causal_features(x,season,t)
        return np.r_[1.,network(f)],sig
    def augment(S):
        cheap_augment(S)
        f=np.stack([causal_features(x,S.season,t)[0] for x,t in zip(S.X,S.orig)])
        S.F=np.c_[np.ones(S.n),network(f)];S.Fraw=S.F.copy()
        return S
    for S in streams:augment(S)
    Z=np.concatenate([S.F[:S.n//2] for S in streams]);K=len(R)
    arr['W0']=np.c_[np.zeros(K-1),np.eye(K-1)]
    arr['P0']=np.linalg.inv(Z.T@Z+np.eye(K))
    small=np.concatenate([S.loss['small'][:S.n//2] for S in streams])
    arr['w_casc']=ops.ridge(Z,small,lam=1.)[0]
    timer=timeit_wall if ledger=='wall' else timeit_cpu
    S=streams[0];x=S.X[0];phi=S.F[0];P=arr['P0'];order=list(range(K-1));timings={}
    for key,fn in [('features',lambda:features(x,S.season,S.orig[0])),
                   ('router_decide',lambda:ops.router_decide(phi,arr['W0'],.01,order)),
                   ('rls_update',lambda:ops.rls_update(arr['W0'][0],P,phi,.01,.995)),
                   ('cascade_decide',lambda:ops.cascade_decide(phi,arr['w_casc'],.01))]:
        med,cv=timer(fn,1000,reps=5);U[key]=med;timings[key]=dict(us=med,cv=cv)
    metadata=dict(routes=R,legacy_cascade=legacy,epochs=chosen,validation_A_history=history,
        feature_mu=mu.tolist(),feature_sd=sd.tolist(),target_mu=ym.tolist(),target_sd=ys.tolist(),
        layers=[dict(weight=w.tolist(),bias=b.tolist()) for w,b in layers],
        W0=arr['W0'].tolist(),P0=P.tolist(),cascade_weights=arr['w_casc'].tolist(),
        numpy_torch_max_abs=float(np.max(np.abs(network(X)-reference))),measured_operations=timings,
        scope='Predictor fitted on validation A; NumPy deployment operations timed at batch one; existing neural costs retained')
    return R,names,depth,U,arr,augment,metadata
