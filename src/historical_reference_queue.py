"""Paid comparator-reference queries with an explicit variable-cost replay trace."""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v,"1")
import argparse
import math
from collections import deque
import heapq
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config as C
import data as D
import sim
import ops
from prep import build_stream, depth_of_name
from train import load_models
from evaluate import load_sel, summarize
from select_val import coins_for

OUT=Path(C.RESULTS)/"historical_queue"
RAW_STEP_US={"ETTh1":3.6e9,"ETTm1":9e8,"Electricity":3.6e9,"Weather":6e8,"Mobile5G":1e6}


def clock_factor(last, i, r, half_life):
    delta=i-last[r]
    assert delta>=0
    value=math.exp2(-min(20.,delta/half_life))
    last[r]=i
    return value


def run_queue(S,R,U,depth,W0,P0,eps,p,delay,coins,interval_us,audit="all",lam=.995,
              probability_rule=None,probability_cost=0.,block=1,block_cost=0.,origin_half_life=None,forget_cost=0.,reference_cost=None):
    if interval_us<=0: raise ValueError("Service interval must be positive")
    n,H,K=S.n,S.H,len(R)
    out=sim.empty_out(n,H,K)
    _,target_lag=S.lags(delay)
    W=W0.copy(); P=[P0.copy() for _ in range(K-1)];last_update=[-1]*(K-1)
    costs=[np.full(n,sim.route_cost(U,r,depth)) for r in R[:-1]]+[np.asarray(reference_cost,dtype=float)]
    assert costs[-1].shape==(n,) and np.isfinite(costs[-1]).all() and (costs[-1]>=0).all()
    pending=[]; replay=deque(); events=[]
    backlog=np.zeros(n); fg=np.zeros(n); arrivals=np.full(n,-1,int); apply_at=np.full(n,-1,int)
    completed=np.full(n,np.nan); debt=0.; max_memory=0.
    losses=[S.loss[r] for r in R]
    cap=1.25*(U["features"]+U["router_decide"]+U["route_depth8"]+U["qt_issue"])
    calcost=U["qt_issue"]+U["qt_update"]
    probabilities=np.full(n,p,dtype=float)
    for i in range(n):
        while pending and pending[0][0]<=i:
            ready,j,robs=heapq.heappop(pending)
            assert i>=j+target_lag and completed[j]<=i*interval_us+1e-7
            factors=[]
            for r in robs:
                factor=lam if origin_half_life is None else clock_factor(last_update,i,r,origin_half_life)
                factors.append(factor)
                W[r],P[r]=ops.rls_update(W[r],P[r],S.F[j],losses[r][j]-losses[-1][j],factor)
            out["c_upd"][i]+=len(robs)*(U["rls_update"]+(forget_cost if origin_half_life is not None else 0.))+(len(robs)+1)*U["path_loss"]
            apply_at[j]=i
            events.append(dict(origin=j,target_ready=j+target_lag,replay_done_us=float(completed[j]),
                               information_ready=ready,update_origin=i,updated_routes=list(robs),forget_factors=factors))
        decision=(i % block == 0)
        if decision:
            k=ops.router_decide(S.F[i],W,eps,list(range(K-1)))
        out["route"][i]=k; out["yhat"][i]=S.preds[R[k]][i]
        out["observed"][i,k]=True
        pi=(p if probability_rule is None else float(probability_rule(W,S.F[i],eps))) if decision else 0.
        assert 0<=pi<=1
        probabilities[i]=pi
        ci=costs[k][i]+block_cost+(U["features"]+U["router_decide"]+probability_cost if decision else U["scale"])
        out["c_inf"][i]=ci; out["c_routes"][i]=costs[k][i]
        if pi>0 and coins[i]<pi:
            if audit=="all":
                queries=[r for r in range(K) if r!=k];robs=tuple(range(K-1))
            else:
                other=K-1 if k!=K-1 else min(int(coins[i]/pi*(K-1)),K-2)
                queries=[other];robs=(k,) if k!=K-1 else (other,)
            # Every query is replayed. Realized cascade work never chooses the audit schedule.
            work=sum(costs[r][i]+U["ctx_copy"] for r in queries)
            out["c_rep"][i]=work;out["c_routes"][i]+=sum(costs[r][i] for r in queries)
            out["audited"][i]=True;out["fallback"][i]=True;out["observed"][i,queries]=True
            replay.append([i,robs,work])
        # All calibration and learner work consumes service, not just the forward pass.
        fg[i]=ci+out["c_aud"][i]+out["c_upd"][i]+calcost
        start_bg=debt+fg[i]
        out["lat"][i]=debt+ci+out["c_aud"][i]+out["c_upd"][i]+U["qt_update"]
        available=max(0.,interval_us-start_bg)
        debt=max(0.,start_bg-interval_us)
        backlog[i]=sum(t[2] for t in replay)
        max_memory=max(max_memory,len(replay)*C.CONTEXT*sim.FLOAT_BYTES+len(pending)*K*H*sim.FLOAT_BYTES)
        used=0.
        while replay and available>0:
            task=replay[0]; amount=min(available,task[2]); task[2]-=amount; available-=amount; used+=amount
            if task[2]<=1e-9:
                j,robs,_=replay.popleft()
                completed[j]=i*interval_us+start_bg+used
                ready=max(j+target_lag,int(np.ceil(completed[j]/interval_us-1e-12)))
                arrivals[j]=ready; heapq.heappush(pending,(ready,j,robs))
        out["pi"][i,:]=pi if audit=="all" else 0.
        if audit!="all":
            if k!=K-1: out["pi"][i,K-1]=pi
            else: out["pi"][i,:]=pi/(K-1)
        out["pi"][i,k]=1.
    out["store_bytes"]=max_memory
    audited=np.flatnonzero(out["audited"]); updated=np.flatnonzero(apply_at>=0)
    finite=audited[np.isfinite(completed[audited])]
    extra=apply_at[updated]-updated-target_lag
    diag=dict(interval_us=float(interval_us),foreground_overload_origins=int((fg>interval_us).sum()),
        foreground_debt_end_us=float(debt),critical_cap_exceedances=int((fg>cap).sum()),
        replay_backlog_max_us=float(backlog.max()),replay_backlog_end_us=float(sum(x[2] for x in replay)),
        replay_unfinished=len(replay),audit_count=len(audited),updates_applied=len(updated),
        extra_update_lag_mean=float(extra.mean()) if len(extra) else 0.,
        extra_update_lag_max=int(extra.max()) if len(extra) else 0,
        replay_finished_after_target=int((completed[finite]>(finite+target_lag)*interval_us).sum()),
        feasible_foreground=bool(not (fg>interval_us).any() and debt==0),max_queue_memory_bytes=max_memory,
        mean_requested_audit_probability=float(probabilities.mean()))
    assert np.isfinite(W).all() and all(np.isfinite(p).all() for p in P)
    return out,diag,events

