"""Test stage: run every method on the held-out test streams under the frozen selections.

Grid: dataset x H x regime (clean/abrupt/gradual) x seed x delay (0/H) x stream.
Writes results/runs.csv (one row per run) and cache/perorigin/*.npz (per-origin series for paired
block-bootstrap statistics), plus results/ipw_estimator.csv (Prop. 1 check) .
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

import config as C
import data as D
import sim
from prep import FULL, build_stream, depth_of_name
from select_val import coins_for
from train import load_models

REG_CODE = {"clean": 0, "abrupt": 1, "gradual": 2}
DEL_CODE = {"0": 0, "H": 1}
IPW_P = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def load_sel(ds, H, seed):
    base = os.path.join(C.FROZEN, f"sel_{ds}_H{H}_s{seed}")
    with open(base + ".json") as f:
        sel = json.load(f)
    z = np.load(base + ".npz")
    return sel, {k: z[k] for k in z.files}


def summarize(S, o, cal, R, roll):
    m, per = sim.metrics(S, o["yhat"], cal, roll)
    cost = o["c_inf"] + o["c_aud"] + o["c_upd"] + o["c_rep"] + cal["c_cal"]
    lat = o["lat"] + cal["lat_cal"]
    m.update(c_inference=float(o["c_inf"].mean()), c_audit=float(o["c_aud"].mean()),
             c_calibration=float(cal["c_cal"].mean()), c_update=float(o["c_upd"].mean()),
             c_replay=float(o["c_rep"].mean()), c_total=float(cost.mean()),
             c_routes=float(o["c_routes"].mean()),
             lat_p50=float(np.percentile(lat, 50)), lat_p95=float(np.percentile(lat, 95)),
             fallback_rate=float(o["fallback"].mean()), audit_rate=float(o["audited"].mean()),
             storage_kb=float((o["store_bytes"] + cal["cal_bytes"]) / 1024.0))
    for k in range(len(R)):
        m[f"use_r{k}"] = float((o["route"] == k).mean())
    per["cost"] = cost
    return m, per


def run_cell(args):
    ds, H, regime = args
    torch.set_num_threads(1)
    assert os.path.exists(C.GATE_RECORD), "gate must be frozen (select_val.py) before the test stage"
    with open(C.GATE_RECORD) as f:
        gate = json.load(f)
    import freeze
    assert freeze.decision_hash(C.FROZEN) == gate["decision_sha256"], \
        "frozen selections do not match the immutable pre-test record"
    U = sim.unit_costs(pd.read_csv(C.UNIT_COSTS), H)
    d = D.load(ds)
    rows, perorigin, ipw_rows, gap_rows = [], {}, [], []
    for seed in C.SEEDS:
        sel, arr = load_sel(ds, H, seed)
        big, small = load_models(ds, H, seed)
        R = sel["routes"]
        names = list(dict.fromkeys(R + [sel["static_best"], sel["rand_mask"]]))
        depth_of = {r: depth_of_name(r) for r in names}
        fn = (np.array(sel["feat_mu"]), np.array(sel["feat_sd"]))
        roll = (sel["roll_W"], sel["roll_psi"])
        q0 = arr["q0"]
        qt = dict(q0=q0, gamma=sel["qt_gamma"])
        for k in range(len(d["eval_idx"])):
            S = build_stream(d, big, small, "test", H, regime, k, names, feat_norm=fn)
            for delay in C.DELAY_MODES:
                def coins(p, code):
                    return coins_for(seed, H, ds, p, code, DEL_CODE[delay], REG_CODE[regime] + 10, k, S.n)
                runs = {}
                runs["full"] = sim.run_static(S, FULL, R, U, depth_of)
                runs["static_best"] = sim.run_static(S, sel["static_best"], R, U, depth_of)
                runs["static_random"] = sim.run_static(S, sel["rand_mask"], R, U, depth_of)
                runs["small"] = sim.run_static(S, "small", R, U, depth_of)
                runs["cascade"] = sim.run_cascade(S, R, U, depth_of, arr["w_casc"], sel["cascade_tau"])
                runs["conf_route"] = sim.run_conf(S, R, U, depth_of, sel["conf_th"])
                for p in ("0.05", "0.2"):
                    runs[f"ipw_p{p}"] = sim.run_ipw_select(S, R, U, depth_of, sel["ipw"][p]["eps"],
                                                           float(p), delay, coins(float(p), 2))
                for p in ("0.0", "0.05", "0.2", "1.0"):
                    runs[f"auditroute_p{p}"] = sim.run_auditroute(
                        S, R, U, depth_of, arr["W0"], arr["P0"], sel["auditroute"][p]["eps"],
                        float(p), delay, coins(float(p), 1))
                for p in ("0.05", "0.2"):
                    runs[f"auditroute_periodic_p{p}"] = sim.run_auditroute(
                        S, R, U, depth_of, arr["W0"], arr["P0"], sel["auditroute"][p]["eps"],
                        float(p), delay, None, schedule="periodic")
                for p in ("0.05", "0.2"):  # revision R1: cheaper single-route audits (eps not re-tuned)
                    runs[f"auditroute_one_p{p}"] = sim.run_auditroute(
                        S, R, U, depth_of, arr["W0"], arr["P0"], sel["auditroute"][p]["eps"],
                        float(p), delay, coins(float(p), 1), audit="one")
                runs["ph_fallback"] = sim.run_ph_fallback(S, sel["static_best"], R, U, depth_of, delay)
                runs["auditroute_cold_p0.2"] = sim.run_auditroute(
                    S, R, U, depth_of, np.zeros_like(arr["W0"]), np.eye(arr["W0"].shape[1]) * 10.0,
                    sel["auditroute"]["0.2"]["eps"], 0.2, delay, coins(0.2, 1))
                runs["small_rls"] = sim.run_small_rls(S, U, delay)
                runs["oracle"] = sim.run_oracle(S, R, U, depth_of)
                oroutes = list(dict.fromkeys(R + [sel["static_best"]]))
                for comp in ("static_best", "cascade"):
                    tgt = float((np.abs(S.Y - runs[comp]["yhat"]).mean(1) / S.scale).mean())
                    runs[f"oracle_matched_{comp}"] = sim.run_oracle_matched(S, oroutes, U, depth_of, tgt)
                for name, o in runs.items():
                    cal = sim.calibrate(S, o["yhat"], delay, "qt", qt, U)
                    m, per = summarize(S, o, cal, R, roll)
                    rows.append(dict(dataset=ds, H=H, regime=regime, delay=delay, seed=seed, stream=k,
                                     method=name, calib="qt", **m))
                    perorigin[f"{seed}|{delay}|{k}|{name}|qt"] = np.stack(
                        [per["loss"], per["is_"], per["cov"], per["cost"]]).astype(np.float32)
                # calibration variants on the full-depth stream and on AuditRoute(p=0.05)
                for name in ("full", "auditroute_p0.05"):
                    o = runs[name]
                    variants = {
                        "aci": dict(gamma=sel["aci_gamma"], init_scores=arr["init_scores"]),
                        "split": dict(q_split=q0),
                        "pathqt": dict(q0=q0, qstart=sel["path_q0"],
                                       gamma=sel["qt_gamma"] * sel["path_q0"]),
                    }
                    for kind, params in variants.items():
                        cal = sim.calibrate(S, o["yhat"], delay, kind, params, U)
                        m, per = summarize(S, o, cal, R, roll)
                        rows.append(dict(dataset=ds, H=H, regime=regime, delay=delay, seed=seed,
                                         stream=k, method=name, calib=kind, **m))
                    if name == "auditroute_p0.05":
                        cal = sim.calibrate(S, o["yhat"], delay, "routeqt", qt, U, route=o["route"],
                                            observed=o["observed"], R=R)
                        m, per = summarize(S, o, cal, R, roll)
                        rows.append(dict(dataset=ds, H=H, regime=regime, delay=delay, seed=seed,
                                         stream=k, method=name, calib="routeqt", **m))
                # ---- Prop. 1 check: IPW route-error estimates under the offline router ----
                if delay == "0" and regime == "clean":
                    chosen = runs["auditroute_p0.0"]["route"]
                    Lm = np.stack([S.loss[r] for r in R], 1)
                    truth = Lm.mean(0)
                    rng = np.random.default_rng([seed, H, k, 991])
                    n = S.n
                    ch = np.zeros((n, len(R)), bool)
                    ch[np.arange(n), chosen] = True
                    for p in IPW_P:
                        u = rng.random((400, n)) < p
                        Ob = ch[None] | u[:, :, None]
                        pi = np.where(ch, 1.0, p)[None]
                        est = (Ob * Lm[None] / pi).mean(1)
                        var_th = (((1 - pi[0]) / pi[0]) * Lm ** 2).sum(0) / n ** 2
                        for r in range(len(R)):
                            ipw_rows.append(dict(dataset=ds, H=H, seed=seed, stream=k, route=r,
                                                 scheme="random", p=p, truth=truth[r],
                                                 mean_est=float(est[:, r].mean()),
                                                 var_emp=float(est[:, r].var()),
                                                 var_prop1=float(var_th[r]),
                                                 unchosen_frac=float((~ch[:, r]).mean())))
                    for r in range(len(R) - 1):  # Prop. 3 information term: gap range and scale
                        g = Lm[:, r] - Lm[:, -1]
                        gap_rows.append(dict(dataset=ds, H=H, seed=seed, stream=k, route=r, n=n,
                                             b_max=float(np.abs(g).max()),
                                             b_q99=float(np.quantile(np.abs(g), 0.99)),
                                             gap_sd=float(g.std()), gap_rms=float(np.sqrt((g ** 2).mean())), mean_full=float(Lm[:, -1].mean()),
                                             gap_mean=float(g.mean())))
                    for period in (5, 20, 24):
                        ests = []
                        for off in range(period):
                            Ob = ch | ((np.arange(n) % period) == off)[:, None]
                            ests.append((Ob * Lm * np.where(ch, 1.0, period)).mean(0))
                        ests = np.array(ests)
                        for r in range(len(R)):
                            ipw_rows.append(dict(dataset=ds, H=H, seed=seed, stream=k, route=r,
                                                 scheme=f"periodic{period}", p=1 / period,
                                                 truth=truth[r], mean_est=float(ests[0, r]),
                                                 var_emp=float(ests[:, r].var()),
                                                 var_prop1=float("nan"),
                                                 unchosen_frac=float((~ch[:, r]).mean())))
    os.makedirs(C.PERORIGIN, exist_ok=True)
    np.savez_compressed(os.path.join(C.PERORIGIN, f"{ds}_H{H}_{regime}.npz"), **perorigin)
    return rows, ipw_rows, gap_rows


def main():
    datasets = sys.argv[1:] or C.DATASET_ORDER
    jobs = [(ds, H, rg) for ds in datasets for H in C.HORIZONS for rg in C.REGIMES]
    rows, ipw, gaps = [], [], []
    with get_context("spawn").Pool(15) as pool:
        for r, ip, gp in pool.imap_unordered(run_cell, jobs):
            rows += r
            ipw += ip
            gaps += gp
            print(f"done {r[0]['dataset']} H={r[0]['H']} {r[0]['regime']} ({len(r)} rows)", flush=True)
    df = pd.DataFrame(rows).sort_values(["dataset", "H", "regime", "delay", "seed", "stream",
                                         "method", "calib"]).reset_index(drop=True)
    df.to_csv(os.path.join(C.OUT, "runs.csv"), index=False, float_format="%.6g")
    pd.DataFrame(ipw).sort_values(["dataset", "H", "seed", "stream", "route", "scheme", "p"]).to_csv(
        os.path.join(C.OUT, "ipw_estimator.csv"), index=False, float_format="%.6g")
    pd.DataFrame(gaps).sort_values(["dataset", "H", "seed", "stream", "route"]).to_csv(
        os.path.join(C.OUT, "gap_stats.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
