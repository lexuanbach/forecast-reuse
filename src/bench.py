"""Measure per-origin unit CPU costs (thread CPU time) at batch size 1 on one thread (Apple M5 Max CPU; NOT an edge
device). Output: results/unit_costs.csv (median microseconds over 3 repeats x N iterations, plus the
coefficient of variation across repeats). The cost ledger in sim.py charges these medians, so every
downstream number is deterministic given this file. Re-running bench.py re-measures (timings vary).
"""
import os
import time

import numpy as np
import pandas as pd
import torch

import config as C
import ops
from models import ResMLP, SmallLinear, macs


def timeit_wall(fn, n, reps=3, warm=200):
    """Per-call wall-clock (perf_counter_ns) median over n calls, median over reps (primary table,
    results/unit_costs.csv, measured 2026-12-11 23:50 before the machine became heavily loaded)."""
    for _ in range(warm):
        fn()
    meds = []
    for _ in range(reps):
        ts = np.empty(n)
        for i in range(n):
            t0 = time.perf_counter_ns()
            fn()
            ts[i] = time.perf_counter_ns() - t0
        meds.append(np.median(ts) / 1000.0)
    return float(np.median(meds)), float(np.std(meds) / (np.mean(meds) + 1e-12))


def timeit_cpu(fn, n, reps=3, warm=200, block=20):
    """Per-call THREAD CPU time (time.thread_time_ns), measured over blocks of `block` calls so the
    clock resolution is negligible; median over blocks, then median over `reps` repeats. CPU time is
    robust to the heavy multi-tenant load on the shared measurement machine (wall-clock is not)."""
    for _ in range(warm):
        fn()
    meds = []
    nb = max(1, n // block)
    for _ in range(reps):
        ts = np.empty(nb)
        for i in range(nb):
            t0 = time.thread_time_ns()
            for _ in range(block):
                fn()
            ts[i] = (time.thread_time_ns() - t0) / block
        meds.append(np.median(ts) / 1000.0)
    return float(np.median(meds)), float(np.std(meds) / (np.mean(meds) + 1e-12))


CLOCK = os.environ.get("P02_CLOCK", "wall")
OUTFILE = os.environ.get("P02_BENCH_OUT", os.path.join(C.RESULTS, "unit_costs.csv"))


RAW = []  # per-repeat medians of every timed op (written next to the table as *_raw.csv)


def timeit(fn, n, reps=3):
    """Returns (median over repeats, CV across repeats); keeps the per-repeat medians in RAW."""
    tf = timeit_wall if CLOCK == "wall" else timeit_cpu
    out = []
    for _ in range(reps):
        m, _ = tf(fn, n, reps=1)
        out.append(m)
    RAW.append(out)
    return float(np.median(out)), float(np.std(out) / (np.mean(out) + 1e-12))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    rows = []
    for H in C.HORIZONS:
        big = ResMLP(C.CONTEXT, H).eval()
        small = SmallLinear(C.CONTEXT, H).eval()
        x = rng.standard_normal(C.CONTEXT)

        def fwd(model, mask):
            with torch.inference_mode():
                xb = torch.from_numpy(x.astype(np.float32))[None, :]
                return model(xb, mask).numpy()[0].astype(np.float64)

        med, cv = timeit(lambda: fwd(small, None), 3000)
        rows.append(dict(H=H, op="route_small", us=med, cv=cv, macs=macs("small", C.CONTEXT, H)))
        for k in range(0, C.N_BLOCKS + 1):
            mask = [i < k for i in range(C.N_BLOCKS)]
            med, cv = timeit(lambda: fwd(big, mask), 2000)
            rows.append(dict(H=H, op=f"route_depth{k}", us=med, cv=cv,
                             macs=macs("big", C.CONTEXT, H, depth=k)))
        F = ops.N_FEAT
        W = rng.standard_normal((3, F))
        phi = rng.standard_normal(F)
        med, cv = timeit(lambda: ops.features_one(x, 24, 12345), 5000)
        rows.append(dict(H=H, op="features", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: ops.scale_one(x), 5000)
        rows.append(dict(H=H, op="scale", us=med, cv=cv, macs=0))
        ph = ops.PageHinkley(warm=0)
        med, cv = timeit(lambda: ph.update(0.5), 5000)
        rows.append(dict(H=H, op="ph_update", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: ops.router_decide(phi, W, 0.0, [0, 1, 2]), 5000)
        rows.append(dict(H=H, op="router_decide", us=med, cv=cv, macs=0))
        wv = rng.standard_normal(F)
        med, cv = timeit(lambda: ops.cascade_decide(phi, wv, 0.0), 5000)
        rows.append(dict(H=H, op="cascade_decide", us=med, cv=cv, macs=0))
        P = np.eye(F)
        med, cv = timeit(lambda: ops.rls_update(wv, P, phi, 0.1, 0.995), 5000)
        rows.append(dict(H=H, op="rls_update", us=med, cv=cv, macs=0))
        # calibrators: one origin = issue for H horizons + update with H arrivals
        hs = np.arange(H)
        errs = (rng.random(H) < 0.1).astype(float)
        sc = rng.random(H)
        qt = ops.QT(np.ones(H), np.full(H, 0.01))
        med, cv = timeit(lambda: qt.issue(1.0), 5000)
        rows.append(dict(H=H, op="qt_issue", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: qt.update(hs, errs), 5000)
        rows.append(dict(H=H, op="qt_update", us=med, cv=cv, macs=0))
        aci = ops.ACI(H, 0.005, rng.random((C.ACI_WINDOW, H)))
        med, cv = timeit(lambda: aci.issue(1.0), 2000)
        rows.append(dict(H=H, op="aci_issue", us=med, cv=cv, macs=0))
        aci2 = ops.ACI(H, 0.0, rng.random((C.ACI_WINDOW, H)))
        med, cv = timeit(lambda: aci2.update(hs, errs, sc), 5000)
        rows.append(dict(H=H, op="aci_update", us=med, cv=cv, macs=0))
        pq = ops.PathQT(1.0, 0.01, np.ones(H))
        med, cv = timeit(lambda: pq.issue(1.0), 5000)
        rows.append(dict(H=H, op="pathqt_issue", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: pq.update(0.0), 5000)
        rows.append(dict(H=H, op="pathqt_update", us=med, cv=cv, macs=0))
        rc = ops.RLSCorrector(H, lam=1.0)
        yh = rng.standard_normal(H)
        med, cv = timeit(lambda: rc.predict(yh, 0.3), 5000)
        rows.append(dict(H=H, op="rlsc_predict", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: rc.update(hs, yh, np.full(H, 0.3), yh), 2000)
        rows.append(dict(H=H, op="rlsc_update", us=med, cv=cv, macs=0))
        acc = np.zeros(4)
        med, cv = timeit(lambda: ops.ipw_update(acc, np.array([0, 2]), np.array([1.0, 2.0]),
                                                np.array([1.0, 0.05])), 5000)
        rows.append(dict(H=H, op="ipw_update", us=med, cv=cv, macs=0))
        med, cv = timeit(lambda: ops.ctx_copy(x), 5000)
        rows.append(dict(H=H, op="ctx_copy", us=med, cv=cv, macs=0))
        # loss computation for an audited path (route error once targets arrive), per route
        yy = rng.standard_normal(H)
        med, cv = timeit(lambda: float(np.abs(yy - yh).mean()), 5000)
        rows.append(dict(H=H, op="path_loss", us=med, cv=cv, macs=0))
        lr = ops.LogRing(H)
        hw = np.abs(yh)
        med, cv = timeit(lambda: lr.write(yh, hw, 1.0, 2.0, 0.05), 5000)
        rows.append(dict(H=H, op="log_record", us=med, cv=cv, macs=0))
        print(f"H={H} done", flush=True)
    df = pd.DataFrame(rows)
    df["us"] = df["us"].round(3)
    df["cv"] = df["cv"].round(4)
    os.makedirs(C.RESULTS, exist_ok=True)
    df.to_csv(OUTFILE, index=False)
    raw = pd.DataFrame([dict(H=r["H"], op=r["op"], rep=j, us=v) for r, reps in zip(rows, RAW)
                        for j, v in enumerate(reps)])
    raw.to_csv(OUTFILE.replace(".csv", "_raw.csv"), index=False, float_format="%.4f")
    print(df.to_string())


if __name__ == "__main__":
    main()
