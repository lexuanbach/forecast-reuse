"""Dataset loading, chronological splits, train-only scaling, and test-stream shift injection.

Downloaded data are treated as untrusted: only CSV/TXT parsing with pandas, nothing executed.
Provenance (URL + SHA-256) is written to results/data_provenance.csv by prepare_all().
"""
import hashlib
import os
import zipfile

import numpy as np
import pandas as pd

import config as C

SOURCES = {
    "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "ETTm1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
    "Electricity": "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
    "Weather": "https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2020{a,b}.zip",
    "synthetic": "generated (seeded, data.make_synthetic)",
    "Mobile5G": "https://github.com/uccmisl/5Gdataset (5G-production-dataset.zip; Raca et al., ACM MMSys 2020)",
    "chronos-bolt-small": "https://huggingface.co/amazon/chronos-bolt-small",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------
def make_synthetic(n=24000, seed=20261211):
    """Regime-switching positive control.

    Easy regime: AR(1) + daily season (a linear forecaster is near-optimal).
    Hard regime: square wave with an episode-specific period (10..40) and phase + season; a fixed
    linear map cannot adapt to the varying period, a deep model can infer it from the context.
    Episodes have geometric lengths (mean 400). The regime is NOT given to any model.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    regime = np.zeros(n, dtype=int)
    t = 0
    x = 0.0
    r = 0
    while t < n:
        length = int(rng.geometric(1 / 400)) + 50
        period = int(rng.integers(10, 41))
        phase = int(rng.integers(0, period))
        amp = rng.uniform(0.8, 1.5)
        for k in range(t, min(n, t + length)):
            season = 0.5 * np.sin(2 * np.pi * k / 24)
            if r == 0:
                x = 0.9 * x + 0.3 * rng.standard_normal()
                y[k] = season + x
            else:
                sq = 1.0 if ((k + phase) % period) < period / 2 else -1.0
                y[k] = season + amp * sq + 0.1 * rng.standard_normal()
            regime[k] = r
        t += length
        r = 1 - r
    return y, regime


def _load_ett(cfg):
    df = pd.read_csv(os.path.join(C.DATA, cfg["file"]))
    cols = [c for c in df.columns if c != "date"]
    tr, va, te = cfg["borders"]
    arr = df[cols].to_numpy(dtype=np.float64)[: tr + va + te].T
    eval_idx = [cols.index(cfg["target"])]
    return arr, cols, eval_idx, (tr, tr + va, tr + va + te)


def _load_electricity(cfg):
    folder = os.path.join(C.DATA, "electricity")
    cache = os.path.join(C.CACHE, "electricity_hourly.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        arr, cols = z["arr"], list(z["cols"])
    else:
        zips = [f for f in os.listdir(folder) if f.endswith(".zip")]
        txts = [f for f in os.listdir(folder) if f.endswith(".txt")]
        if txts:
            src = open(os.path.join(folder, txts[0]), "r")
        else:
            zf = zipfile.ZipFile(os.path.join(folder, zips[0]))
            name = [n for n in zf.namelist() if n.endswith(".txt") and "MACOSX" not in n][0]
            src = zf.open(name)
        df = pd.read_csv(src, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
        df = df.astype(np.float64)
        df = df.loc["2012-01-01 00:15:00":"2015-01-01 00:00:00"]
        # 15-min kW readings -> hourly mean (interval-ending timestamps grouped by hour)
        hourly = df.groupby(np.arange(len(df)) // 4).mean()
        good = [c for c in hourly.columns if (hourly[c] > 0).mean() > 0.999]
        good = sorted(good)[: cfg["n_train_clients"]]
        arr = hourly[good].to_numpy().T
        cols = good
        os.makedirs(C.CACHE, exist_ok=True)
        np.savez(cache, arr=arr, cols=np.array(cols))
    T = arr.shape[1]
    a, b, _ = cfg["split"]
    tr, va = int(T * a), int(T * (a + b))
    return arr, cols, list(range(cfg["n_eval_streams"])), (tr, va, T)


def _load_weather(cfg):
    folder = os.path.join(C.DATA, "weather_jena_2020")
    frames = []
    for part in ("a", "b"):
        zf = zipfile.ZipFile(os.path.join(folder, f"mpi_roof_2020{part}.zip"))
        with zf.open(f"mpi_roof_2020{part}.csv") as f:
            frames.append(pd.read_csv(f, encoding="latin1"))
    df = pd.concat(frames, ignore_index=True)
    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    df = df.drop_duplicates("Date Time").set_index("Date Time").sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -9998)
    grid = pd.date_range(df.index[0], df.index[-1], freq="10min")
    df = df.reindex(grid).interpolate(limit_direction="both")
    cols = list(df.columns)
    arr = df.to_numpy(dtype=np.float64).T
    T = arr.shape[1]
    a, b, _ = cfg["split"]
    tr, va = int(T * a), int(T * (a + b))
    return arr, cols, [cols.index(cfg["target"])], (tr, va, T)


def _load_mobile5g(cfg):
    """Client-side 5G/LTE downlink throughput traces from a major Irish operator (UCC 5G dataset).
    The n_traces longest traces (selected by length only) are truncated to a common length; target is
    log1p(DL_bitrate in kbit/s) on a 1-s grid (duplicates dropped, gaps forward-filled). Each trace is
    split chronologically 70/10/20; every trace is an evaluation stream. Parsed as CSV only."""
    cache = os.path.join(C.CACHE, "mobile5g.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        arr, cols = z["arr"], list(z["cols"])
    else:
        zf = zipfile.ZipFile(os.path.join(C.DATA, "ucc5g", "raw", "5G-production-dataset.zip"))
        series = []
        for n in sorted(zf.namelist()):
            if not n.endswith(".csv") or "MACOSX" in n:
                continue
            with zf.open(n) as f:
                df = pd.read_csv(f, usecols=["Timestamp", "DL_bitrate"])
            ts = pd.to_datetime(df["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
            v = pd.to_numeric(df["DL_bitrate"], errors="coerce")
            sr = pd.Series(v.values, index=ts).dropna()
            sr = sr[~sr.index.isna()]
            sr = sr[~sr.index.duplicated()].sort_index()
            grid = pd.date_range(sr.index[0], sr.index[-1], freq="1s")
            sr = sr.reindex(grid).ffill()
            series.append((len(sr), n.replace("5G-production-dataset/", ""), np.log1p(sr.to_numpy(np.float64))))
        series.sort(key=lambda r: (-r[0], r[1]))
        top = series[: cfg["n_traces"]]
        T = min(r[0] for r in top)
        arr = np.stack([r[2][:T] for r in top])
        cols = [r[1] for r in top]
        os.makedirs(C.CACHE, exist_ok=True)
        np.savez(cache, arr=arr, cols=np.array(cols))
    T = arr.shape[1]
    a, b, _ = cfg["split"]
    tr, va = int(T * a), int(T * (a + b))
    return arr, cols, list(range(arr.shape[0])), (tr, va, T)


def load(name):
    """Return dict: series (n_ch, T) standardized by train-only stats, eval_idx, borders, scale."""
    cfg = C.DATASETS[name]
    if cfg["kind"] == "synthetic":
        y, regime = make_synthetic()
        arr = y[None, :]
        cols = ["y"]
        T = len(y)
        a, b, _ = cfg["split"]
        borders = (int(T * a), int(T * (a + b)), T)
        eval_idx = [0]
    elif cfg["kind"] == "ett":
        arr, cols, eval_idx, borders = _load_ett(cfg)
    elif cfg["kind"] == "electricity":
        arr, cols, eval_idx, borders = _load_electricity(cfg)
    elif cfg["kind"] == "mobile5g":
        arr, cols, eval_idx, borders = _load_mobile5g(cfg)
    else:
        arr, cols, eval_idx, borders = _load_weather(cfg)
    tr = borders[0]
    mu = arr[:, :tr].mean(axis=1, keepdims=True)
    sd = arr[:, :tr].std(axis=1, keepdims=True) + 1e-8
    z = (arr - mu) / sd
    m = cfg["season"]
    scale = np.array([np.mean(np.abs(z[i, m:tr] - z[i, :tr - m])) for i in range(z.shape[0])])
    out = dict(name=name, series=z.astype(np.float64), cols=cols, eval_idx=eval_idx,
               borders=borders, scale=scale, season=m, stride=cfg["stride"])
    if cfg["kind"] == "synthetic":
        out["regime"] = regime
    return out


def inject_shift(y, borders, regime):
    """Apply a documented shift to the TEST portion of a standardized stream (copy returned).

    abrupt : for t >= change point tau (50% into test): y' = m + amp*(y-m) + level + noise
    gradual: weight w_t ramps linearly 0->1 between 25% and 75% of test, constant after;
             y' = m + (1+(amp-1)w)(y-m) + level*w + w*noise
    m = mean of the test segment before 25% (fixed reference level); noise ~ N(0, noise_sd^2),
    seeded independently of models. Inputs (contexts) and targets see the same shifted stream.
    """
    if regime == "clean":
        return y.copy(), None
    s = C.SHIFT
    _, te0, te1 = borders[0], borders[1], borders[2]
    n = te1 - te0
    yy = y.copy()
    seg = yy[te0:te1]
    m = seg[: int(0.25 * n)].mean()
    rng = np.random.default_rng(s["seed"])
    noise = rng.standard_normal(n) * s["noise_sd"]
    idx = np.arange(n)
    if regime == "abrupt":
        w = (idx >= int(s["abrupt_at"] * n)).astype(float)
        cp = te0 + int(s["abrupt_at"] * n)
    else:
        a0, a1 = int(s["ramp"][0] * n), int(s["ramp"][1] * n)
        w = np.clip((idx - a0) / (a1 - a0), 0, 1)
        cp = te0 + a0
    amp = 1 + (s["amp"] - 1) * w
    yy[te0:te1] = m + amp * (seg - m) + s["level"] * w + w * noise
    return yy, cp


def origins(borders, split, H, stride, L=C.CONTEXT):
    tr, va, te = borders
    if split == "val":
        lo, hi = tr, va - H
    elif split == "test":
        lo, hi = va, te - H
    else:
        raise ValueError(split)
    lo = max(lo, L)
    return np.arange(lo, hi + 1, stride)


def windows(y, orig, H, L=C.CONTEXT):
    idx = orig[:, None] + np.arange(-L, 0)[None, :]
    X = y[idx]
    tidx = orig[:, None] + np.arange(0, H)[None, :]
    Y = y[tidx]
    return X, Y


LICENSES = {
    "ETTh1": "CC BY-ND 4.0 (ETDataset; downloaded, not redistributed)",
    "ETTm1": "CC BY-ND 4.0 (ETDataset; downloaded, not redistributed)",
    "Weather": "CC BY 4.0 (MPI-BGC Jena weather station, per bgc-jena.mpg.de/wetter)",
    "Electricity": "CC BY 4.0 (UCI ElectricityLoadDiagrams20112014, doi:10.24432/C58C86)",
    "synthetic": "generated by the artifact",
    "Mobile5G": "GPL-3.0 (uccmisl/5Gdataset repository licence; downloaded, not redistributed)",
    "chronos-bolt-small": "Apache-2.0 (amazon/chronos-bolt-small model weights, Hugging Face)",
}


def provenance_rows():
    rows = []
    files = {
        "ETTh1": [os.path.join(C.DATA, "ETTh1", "ETTh1.csv")],
        "ETTm1": [os.path.join(C.DATA, "ETTm1", "ETTm1.csv")],
        "Weather": [os.path.join(C.DATA, "weather_jena_2020", f"mpi_roof_2020{p}.zip") for p in "ab"],
    }
    files["Mobile5G"] = [os.path.join(C.DATA, "ucc5g", "raw", "5G-production-dataset.zip")]
    hub = os.path.join(C.DATA, "hf", "hub", "models--amazon--chronos-bolt-small", "snapshots")
    if os.path.isdir(hub):  # zero-shot backbone of the Chronos extension (weights, not data)
        files["chronos-bolt-small"] = [os.path.join(hub, v, f) for v in sorted(os.listdir(hub))
                                       for f in ("model.safetensors", "config.json")]
    ef = os.path.join(C.DATA, "electricity")
    if os.path.isdir(ef):
        files["Electricity"] = [os.path.join(ef, f) for f in sorted(os.listdir(ef))
                                if f.endswith(".zip") or f.endswith(".txt")]
    for name, paths in files.items():
        for p in paths:
            if os.path.exists(p):
                rows.append(dict(dataset=name, source=SOURCES[name], license=LICENSES[name], file=os.path.relpath(p, C.DATA),
                                 bytes=os.path.getsize(p), sha256=sha256(p)))
    rows.append(dict(dataset="synthetic", source=SOURCES["synthetic"], license=LICENSES["synthetic"], file="-",
                     bytes=0, sha256="-"))
    return rows
