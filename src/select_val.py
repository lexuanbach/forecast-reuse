"""Validation stage: every selection, threshold and hyper-parameter is fixed here on the validation
split ONLY (val-A = first half: fitting; val-B = second half: tuning), then frozen to
results/frozen/. The pilot gate (config.GATE) is frozen, once, to the read-only record
results/frozen_record/GATE_RECORD.json before any test stream is touched; later runs never rewrite it and
abort if their decisions differ from it (freeze.decision_hash). evaluate.py refuses to run without it.
"""
import hashlib
import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

import config as C
import data as D
import ops
import sim
from prep import FULL, build_stream, candidate_masks, depth_of_name, subset
from train import load_models

EPS_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]
IPW_EPS_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
FRAC_GRID = [round(0.1 * i, 1) for i in range(11)]


def ds_index(ds):
    return C.DATASET_ORDER.index(ds)


def coins_for(seed, H, ds, p, split_code, delay_code=0, regime_code=0, stream=0, n=0):
    rng = np.random.default_rng([seed, H, ds_index(ds), int(round(p * 1000)), split_code,
                                 delay_code, regime_code, stream])
    return rng.random(n)


def pooled(streams, outs, key_loss=True):
    num = sum(float(o["loss"].sum()) for o in outs)
    den = sum(len(o["loss"]) for o in outs)
    return num / den


def policy_cost(o):
    return o["c_inf"] + o["c_aud"] + o["c_upd"] + o["c_rep"]


def evaluate_policy(streams, fn):
    losses, costs = [], []
    for k, S in enumerate(streams):
        o = fn(S, k)
        losses.append(np.abs(S.Y - o["yhat"]).mean(1) / S.scale)
        costs.append(policy_cost(o))
    return float(np.concatenate(losses).mean()), float(np.concatenate(costs).mean())


def pick(results, limit):
    """results: list of (param, loss, cost). Cheapest feasible; else lowest loss."""
    feas = [r for r in results if r[1] <= limit]
    if feas:
        return min(feas, key=lambda r: (r[2], r[1]))
    return min(results, key=lambda r: (r[1], r[2]))


def select_one(args):
    ds, H, seed = args
    torch.set_num_threads(1)
    U = sim.unit_costs(pd.read_csv(C.SELECT_UNIT_COSTS), H)
    d = D.load(ds)
    big, small = load_models(ds, H, seed)
    cands = candidate_masks(seed)
    routes_all = ["small", FULL] + [c for c in cands if c != FULL]
    streams = [build_stream(d, big, small, "val", H, "clean", k, routes_all)
               for k in range(len(d["eval_idx"]))]
    A = [subset(S, 0, S.n // 2) for S in streams]
    B = [subset(S, S.n // 2, S.n) for S in streams]
    Fa = np.concatenate([S.Fraw for S in A])
    mu, sd = Fa.mean(0), Fa.std(0) + 1e-8
    mu[0], sd[0] = 0.0, 1.0
    for S in A + B:
        S.F = ops.standardize(S.Fraw, mu, sd)
    lossA = {r: float(np.concatenate([S.loss[r] for S in A]).mean()) for r in routes_all}
    lossB = {r: float(np.concatenate([S.loss[r] for S in B]).mean()) for r in routes_all}
    depth_of = {r: depth_of_name(r) for r in routes_all}
    best_at = {}
    for k in range(1, C.N_BLOCKS + 1):
        ck = [r for r in routes_all if r != "small" and depth_of[r] == k]
        best_at[k] = min(ck, key=lambda r: lossA[r])
    R = ["small", best_at[C.ROUTE_DEPTHS[0]], best_at[C.ROUTE_DEPTHS[1]], FULL]
    limit = (1 + C.TOL) * lossB[FULL]
    # ---- static best (cheapest within tolerance on val-B) ----
    st_c = ["small"] + [best_at[k] for k in range(1, C.N_BLOCKS + 1)]
    feas = [r for r in st_c if lossB[r] <= limit]
    static_best = min(feas, key=lambda r: sim.route_cost(U, r, depth_of))
    # ---- router warm start (ridge on val-A, gaps to the full route) ----
    FA = np.concatenate([S.F for S in A])
    W0 = np.zeros((len(R) - 1, ops.N_FEAT))
    for j, r in enumerate(R[:-1]):
        g = np.concatenate([S.loss[r] - S.loss[FULL] for S in A])
        W0[j], P0 = ops.ridge(FA, g, lam=1.0)
    # ---- cascade: predicted small-model loss ----
    ls = np.concatenate([S.loss["small"] for S in A])
    w_casc, _ = ops.ridge(FA, ls, lam=1.0)
    predA = FA @ w_casc
    res = []
    for f in FRAC_GRID:  # f = fraction escalated on val-A
        tau = float(np.quantile(predA, 1 - f)) if f > 0 else float(predA.max() + 1)
        if f == 1.0:
            tau = float(predA.min() - 1)
        l, c = evaluate_policy(B, lambda S, k: sim.run_cascade(S, R, U, depth_of, w_casc, tau))
        res.append((tau, l, c))
    tau_c = pick(res, limit)
    # ---- naive confidence routing (volatility thresholds) ----
    volA = np.concatenate([S.F[:, 1] for S in A])
    res = []
    for f in FRAC_GRID:  # f = fraction routed below the full route
        th = [float(np.quantile(volA, f * q)) for q in (1 / 3, 2 / 3, 1.0)] if f > 0 else [-1e9] * 3
        l, c = evaluate_policy(B, lambda S, k: sim.run_conf(S, R, U, depth_of, th))
        res.append((th, l, c))
    th_conf = pick(res, limit)
    # ---- AuditRoute: tolerance eps per audit rate ----
    ar = {}
    for p in C.AUDIT_P:
        res = []
        for e in EPS_GRID:
            eps = e * lossA[FULL]
            l, c = evaluate_policy(B, lambda S, k: sim.run_auditroute(
                S, R, U, depth_of, W0, P0, eps, p, "0",
                coins_for(seed, H, ds, p, 1, stream=k, n=S.n)))
            res.append((eps, l, c))
        ar[str(p)] = pick(res, limit)
    # ---- IPW route selection ----
    ipw = {}
    for p in (0.05, 0.2):
        res = []
        for e in IPW_EPS_GRID:
            l, c = evaluate_policy(B, lambda S, k: sim.run_ipw_select(
                S, R, U, depth_of, e, p, "0", coins_for(seed, H, ds, p, 2, stream=k, n=S.n)))
            res.append((e, l, c))
        ipw[str(p)] = pick(res, limit)
    # ---- random matched-depth mask ----
    o = [sim.run_auditroute(S, R, U, depth_of, W0, P0, ar["0.05"][0], 0.05, "0",
                            coins_for(seed, H, ds, 0.05, 1, stream=k, n=S.n)) for k, S in enumerate(B)]
    route_part = float(np.mean(np.concatenate([x["c_inf"] for x in o]))) - U["features"] - U["router_decide"]
    dcost = [abs(U[f"route_depth{k}"] - route_part) for k in range(1, C.N_BLOCKS + 1)]
    k_match = int(np.argmin(dcost)) + 1
    rng = np.random.default_rng(777 + seed + H)
    sel = set(rng.choice(C.N_BLOCKS, k_match, replace=False).tolist())
    if C.BACKBONE.startswith("chronos"):  # block 0 holds the position bias: keep it, randomise the rest
        sel = {0} | set((1 + rng.choice(C.N_BLOCKS - 1, k_match - 1, replace=False)).tolist())
    rand_mask = "m" + "".join("1" if i in sel else "0" for i in range(C.N_BLOCKS))
    if k_match == C.N_BLOCKS:
        rand_mask = FULL
    # ---- calibration hyper-parameters (full route stream) ----
    scA = np.concatenate([np.abs(S.Y - S.preds[FULL]) / S.sig[:, None] for S in A])
    q0 = np.quantile(scA, 1 - C.ALPHA, axis=0)
    best = None
    for g in C.QT_GAMMA_GRID:
        isv = []
        for S in B:
            cal = sim.calibrate(S, S.preds[FULL], "0", "qt", dict(q0=q0, gamma=g), U)
            m, _ = sim.metrics(S, S.preds[FULL], cal)
            isv.append(m["iscore"])
        if best is None or np.mean(isv) < best[1]:
            best = (g, float(np.mean(isv)))
    qt_gamma = best[0]
    best = None
    for g in C.ACI_GAMMA_GRID:
        isv = []
        for S in B:
            cal = sim.calibrate(S, S.preds[FULL], "0", "aci", dict(gamma=g, init_scores=scA[-C.ACI_WINDOW:]), U)
            m, _ = sim.metrics(S, S.preds[FULL], cal)
            isv.append(m["iscore"])
        if best is None or np.mean(isv) < best[1]:
            best = (g, float(np.mean(isv)))
    aci_gamma = best[0]
    # path score normaliser c_h = q0; tracked scalar starts at the val-A (1-alpha) quantile
    path_sc = np.max(scA / q0[None, :], axis=1)
    path_q0 = float(np.quantile(path_sc, 1 - C.ALPHA))
    # ---- rolling-coverage window and recovery tolerance from val-B full+QT ----
    S0 = B[0]
    cal = sim.calibrate(S0, S0.preds[FULL], "0", "qt", dict(q0=q0, gamma=qt_gamma), U)
    _, per = sim.metrics(S0, S0.preds[FULL], cal)
    Wr, psi = None, None
    for w in (24, 48, 96, 192, 384):
        if w >= len(per["cov"]):
            break
        rc = np.convolve(per["cov"], np.ones(w) / w, mode="valid")
        Wr = w
        if rc.std() <= 0.05:
            break
    rc = np.convolve(per["cov"], np.ones(Wr) / Wr, mode="valid")
    psi = float(max(0.0, (1 - C.ALPHA) - np.quantile(rc, 0.05)))
    sel = dict(
        dataset=ds, H=H, seed=seed, routes=R, static_best=static_best, rand_mask=rand_mask,
        k_match=k_match, best_at={str(k): v for k, v in best_at.items()},
        lossA={r: lossA[r] for r in R + [static_best, rand_mask] if r in lossA},
        lossB={r: lossB[r] for r in R + [static_best, rand_mask] if r in lossB},
        static_cands_lossB={r: lossB[r] for r in st_c},
        tol_limit=limit, cascade_tau=tau_c[0], cascade_valB=(tau_c[1], tau_c[2]),
        conf_th=th_conf[0], conf_valB=(th_conf[1], th_conf[2]),
        auditroute={p: dict(eps=v[0], lossB=v[1], costB=v[2]) for p, v in ar.items()},
        ipw={p: dict(eps=v[0], lossB=v[1], costB=v[2]) for p, v in ipw.items()},
        qt_gamma=qt_gamma, aci_gamma=aci_gamma, path_q0=path_q0, roll_W=Wr, roll_psi=psi,
        feat_mu=mu.tolist(), feat_sd=sd.tolist(),
    )
    os.makedirs(C.FROZEN, exist_ok=True)
    base = os.path.join(C.FROZEN, f"sel_{ds}_H{H}_s{seed}")
    np.savez(base + ".npz", W0=W0, P0=P0, w_casc=w_casc, q0=q0, init_scores=scA[-C.ACI_WINDOW:])
    with open(base + ".json", "w") as f:
        json.dump(sel, f, indent=1, sort_keys=True)
    return ds, H, seed, static_best, R, ar["0.05"]


def freeze_gate():
    """Record the selection hashes. The pre-test GATE_RECORD is written only if absent (first freeze),
    then made read-only; later `select` runs never rewrite it and abort if any DECISION differs."""
    import stat
    import freeze
    cur = dict(bytes_sha256=freeze.bytes_hash(C.FROZEN), decision_sha256=freeze.decision_hash(C.FROZEN),
               n_selection_files=len(freeze.sel_files(C.FROZEN)))
    with open(os.path.join(C.FROZEN, "selection_hashes.json"), "w") as f:
        json.dump(cur, f, indent=1, sort_keys=True)
    if os.path.exists(C.GATE_RECORD):
        with open(C.GATE_RECORD) as f:
            rec = json.load(f)
        if rec["decision_sha256"] != cur["decision_sha256"]:
            raise SystemExit("validation selections differ from the immutable pre-test record "
                             f"{C.GATE_RECORD}; refusing to continue")
        print(f"selections match the immutable record (decision hash {cur['decision_sha256'][:12]})")
        return
    rec = dict(gate=dict(C.GATE), decision_sha256=cur["decision_sha256"],
               bytes_sha256=cur["bytes_sha256"], n_selection_files=cur["n_selection_files"],
               frozen_before_test=True)
    os.makedirs(os.path.dirname(C.GATE_RECORD), exist_ok=True)
    with open(C.GATE_RECORD, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    os.chmod(C.GATE_RECORD, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def main():
    datasets = sys.argv[1:] or C.DATASET_ORDER
    jobs = [(ds, H, s) for ds in datasets for H in C.HORIZONS for s in C.SEEDS]
    with get_context("spawn").Pool(15) as pool:
        for ds, H, seed, sb, R, a05 in pool.imap_unordered(select_one, jobs):
            print(f"selected {ds} H={H} s={seed}: static={sb} R={R} AR(.05)={a05}", flush=True)
    freeze_gate()


if __name__ == "__main__":
    main()
