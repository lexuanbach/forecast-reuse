"""Online protocol simulator with an explicit information-access discipline and cost ledger.

Time convention: at origin t the context is y[t-L..t-1]; the h-step target (h=1..H) is y[t+h-1].
It becomes usable at origins t' >= t + h + delta (delta = extra pipeline delay). With origin stride s
this is k_h = ceil((h+delta)/s) origins later. A policy only ever reads:
  * the context of the current origin and cheap features computed from it;
  * predictions of routes it EXECUTED at that origin (chosen route, at-origin audits) or REPLAYED
    later with the identical frozen model version (deferred audits);
  * targets/errors whose arrival time has passed.
Route forecasts are precomputed in batch for speed (the backbone is frozen, so a batch-1 forward at
the origin returns the same values up to float rounding; checked in validate_cost.py); the ledger
charges measured batch-1 unit costs (bench.py) for every forward the protocol would execute.

C_total = C_inference + C_audit + C_calibration + C_update + C_replay (microseconds per origin).
"""
from collections import deque

import numpy as np

import config as C
import ops

FLOAT_BYTES = 4


# ------------------------------------------------------------------------------------------
class Stream:
    """All arrays for one evaluation stream (one split, one regime)."""

    def __init__(self, orig, X, Y, sig, F, scale, preds, season, stride, H, fd, cp=None):
        self.orig, self.X, self.Y, self.sig, self.F = orig, X, Y, sig, F
        self.scale, self.preds, self.season, self.stride, self.H = scale, preds, season, stride, H
        self.n = len(orig)
        self.fd = fd
        self.cp = cp
        self.loss = {r: np.abs(Y - P).mean(1) / scale for r, P in preds.items()}

    def lags(self, delay):
        d = 0 if delay == "0" else self.H
        h = np.arange(1, self.H + 1)
        k_h = np.ceil((h + d) / self.stride).astype(int)
        return k_h, int(k_h[-1])


def unit_costs(df, H):
    sub = df[df.H == H]
    return {r.op: float(r.us) for r in sub.itertuples()}


def route_cost(U, rname, depth_of):
    if rname == "small":
        return U["route_small"]
    return U[f"route_depth{depth_of[rname]}"]


def empty_out(n, H, K):
    return dict(yhat=np.zeros((n, H)), route=np.full(n, -1), c_routes=np.zeros(n), c_inf=np.zeros(n), c_aud=np.zeros(n),
                c_upd=np.zeros(n), c_rep=np.zeros(n), lat=np.zeros(n), fallback=np.zeros(n, bool),
                c_server=np.zeros(n), up_bytes=np.zeros(n),
                observed=np.zeros((n, K), bool), pi=np.ones((n, K)), audited=np.zeros(n, bool),
                store_bytes=0.0)


# ------------------------------------------------------------------------------------------
# Routing policies. R = list of route names ordered by cost (cheapest first, R[-1] = full).
# ------------------------------------------------------------------------------------------
def run_static(S, rname, R, U, depth_of):
    out = empty_out(S.n, S.H, len(R))
    out["yhat"] = S.preds[rname].copy()
    c = route_cost(U, rname, depth_of)
    out["c_inf"][:] = c + U["scale"]  # sigma-hat for the interval (routed methods get it from features)
    out["c_routes"][:] = c
    out["lat"][:] = c + U["scale"]
    if rname in R:
        out["route"][:] = R.index(rname)
        out["observed"][:, R.index(rname)] = True
    return out


def run_oracle(S, R, U, depth_of):
    """Hindsight: cheapest route whose realised loss <= full route's (unattainable bound)."""
    out = empty_out(S.n, S.H, len(R))
    full = S.loss[R[-1]]
    choice = np.full(S.n, len(R) - 1)
    for k in range(len(R) - 2, -1, -1):
        ok = S.loss[R[k]] <= full
        choice[ok] = k
    for k, r in enumerate(R):
        m = choice == k
        out["yhat"][m] = S.preds[r][m]
        out["c_inf"][m] = route_cost(U, r, depth_of)
    out["route"] = choice
    out["c_routes"] = out["c_inf"].copy()
    out["c_inf"] = out["c_inf"] + U["scale"]  # sigma-hat, charged like every static comparator (R5)
    out["lat"] = out["c_inf"].copy()
    return out


def run_oracle_matched(S, routes, U, depth_of, target):
    """Hindsight oracle at matched accuracy (post-hoc diagnostic): per origin pick
    argmin_r c_r + lam * loss_r, with lam the smallest value whose mean loss <= target. Charged route
    compute plus the sigma-hat and calibration overheads every static comparator pays (no features,
    decisions or audits): an upper bound on the routing opportunity. `c_routes` keeps route compute only."""
    c = np.array([route_cost(U, r, depth_of) for r in routes])
    Lm = np.stack([S.loss[r] for r in routes], 1)
    lo, hi = -3.0, 7.0
    best = None
    for _ in range(60):
        mid = (lo + hi) / 2
        ch = np.argmin(c[None, :] + (10 ** mid) * Lm, axis=1)
        if Lm[np.arange(S.n), ch].mean() <= target:
            hi, best = mid, ch
        else:
            lo = mid
    if best is None:
        best = np.argmin(Lm, axis=1)
    out = empty_out(S.n, S.H, len(routes))
    for k, r in enumerate(routes):
        m = best == k
        out["yhat"][m] = S.preds[r][m]
    out["c_inf"] = c[best] + U["scale"]  # sigma-hat, charged like every static comparator (R5)
    out["c_routes"] = c[best].copy()
    out["route"] = best
    out["lat"] = out["c_inf"].copy()
    return out


def run_conf(S, R, U, depth_of, thresholds):
    """Naive confidence routing on the volatility feature (no learning from audits)."""
    out = empty_out(S.n, S.H, len(R))
    vol = S.F[:, 1]
    choice = np.searchsorted(np.asarray(thresholds), vol)  # low volatility -> cheap route
    choice = np.minimum(choice, len(R) - 1)
    for k, r in enumerate(R):
        m = choice == k
        out["yhat"][m] = S.preds[r][m]
        out["c_inf"][m] = U["features"] + U["router_decide"] + route_cost(U, r, depth_of)
        out["c_routes"][m] = route_cost(U, r, depth_of)
    out["route"] = choice
    out["observed"][np.arange(S.n), choice] = True
    out["lat"] = out["c_inf"].copy()
    return out


def run_cascade(S, R, U, depth_of, w, tau):
    out = empty_out(S.n, S.H, len(R))
    esc = (S.F @ w) > tau
    out["yhat"] = np.where(esc[:, None], S.preds[R[-1]], S.preds["small"])
    out["c_inf"] = (U["features"] + U["cascade_decide"] + U["route_small"]
                    + esc * route_cost(U, R[-1], depth_of))
    out["c_routes"] = U["route_small"] + esc * route_cost(U, R[-1], depth_of)
    out["route"] = np.where(esc, len(R) - 1, 0)
    out["lat"] = out["c_inf"].copy()
    return out


# Audit-cost ledger mode (revision R5 what-ifs; decisions and accuracy are unaffected):
#   local   - audits execute (or replay) every unchosen route on the device (main ledger);
#   nested  - nested early exits: one forward to full depth yields every exit, so an audit costs the
#             remaining blocks c_full - c_chosen (+ the separate small model if it was not chosen);
#   offload - audits run on an edge server: the device pays serialisation + airtime of the context upload
#             and of the returned route forecasts (AUDIT["dev_cost"]); server compute is tallied apart.
AUDIT = dict(mode="local", dev_cost=0.0, up_bytes=0.0)


def nested_audit_cost(U, R, depth_of, k, robs):
    K = len(R)
    c_full = route_cost(U, R[-1], depth_of)
    need = set(robs) | ({K - 1} if k != K - 1 else set())
    need.discard(k)
    cost = 0.0
    deep = [j for j in need if j != 0]
    if deep:
        start = 0.0 if R[k] == "small" else route_cost(U, R[k], depth_of)
        top = max(route_cost(U, R[j], depth_of) for j in deep)
        cost += max(top - start, 0.0) if R[k] != "small" else top
    if 0 in need and R[0] == "small":
        cost += U["route_small"]
    # every additional exit read out needs its own head (Chronos: decoder + output head; ResMLP: no op, 0)
    cost += U.get("exit_head", 0.0) * max(len(deep) - (1 if R[k] == "small" else 0), 0)
    return cost


def hard_limit(U, R, depth_of):
    return 1.25 * (U["features"] + U["router_decide"] + route_cost(U, R[-1], depth_of) + U["qt_issue"])


def _audit_split(U, R, depth_of, k, budget):
    at, deferred = [], []
    for j in range(len(R)):
        if j == k:
            continue
        c = route_cost(U, R[j], depth_of)
        if c <= budget:
            at.append(j)
            budget -= c
        else:
            deferred.append(j)
    return at, deferred


def run_auditroute(S, R, U, depth_of, W0, P0, eps, p, delay, coins, schedule="random", lam=0.995,
                   learn=True, audit="all"):
    """AuditRoute: cheapest route whose predicted gap to the reference (full) route is <= eps.
    Gap predictors (one RLS per non-reference route) are warm-started offline on validation data
    and updated online ONLY from randomised audits (both the route and the reference executed at
    the same origin), once the whole path target has arrived (k_path origins later)."""
    n, H, K = S.n, S.H, len(R)
    out = empty_out(n, H, K)
    _, k_path = S.lags(delay)
    W = W0.copy()
    P = [P0.copy() for _ in range(K - 1)]
    pending = deque()
    Bmax = hard_limit(U, R, depth_of)
    period = int(round(1 / p)) if p > 0 else 0
    costs = [route_cost(U, r, depth_of) for r in R]
    order = list(range(K - 1))
    held = 0.0
    full_loss = S.loss[R[-1]]
    route_losses = [S.loss[r] for r in R]
    for i in range(n):
        while pending and pending[0][0] <= i:
            _, j, robs = pending.popleft()
            if learn:
                for r in robs:
                    W[r], P[r] = ops.rls_update(W[r], P[r], S.F[j], route_losses[r][j] - full_loss[j], lam)
            out["c_upd"][i] += len(robs) * U["rls_update"] + (len(robs) + 1) * U["path_loss"]
        k = ops.router_decide(S.F[i], W, eps, order)
        out["route"][i] = k
        out["yhat"][i] = S.preds[R[k]][i]
        ci = U["features"] + U["router_decide"] + costs[k]
        out["c_inf"][i] = ci
        out["c_routes"][i] = costs[k]
        out["observed"][i, k] = True
        if schedule == "random":
            do_audit = p > 0 and coins[i] < p
        else:
            do_audit = period > 0 and (i % period) == 0
        lat = ci
        if do_audit:
            if audit == "all":
                at, deferred = _audit_split(U, R, depth_of, k, Bmax - ci)
                robs = list(range(K - 1))
            else:  # "one": one extra route -> one gap. Chosen != full: run full (gap of chosen route);
                # chosen == full: run one uniformly drawn cheaper route (draw from the audit coin itself).
                j_run = K - 1 if k != K - 1 else min(int(coins[i] / p * (K - 1)), K - 2)
                robs = [k] if k != K - 1 else [j_run]
                at, deferred = ([j_run], []) if costs[j_run] <= Bmax - ci else ([], [j_run])
            executed = at + deferred
            if AUDIT["mode"] == "local":
                out["c_aud"][i] = sum(costs[j] for j in at)
                out["c_rep"][i] = sum(costs[j] + U["ctx_copy"] for j in deferred)
                out["fallback"][i] = len(deferred) > 0
                out["c_routes"][i] += sum(costs[j] for j in executed)
                held += FLOAT_BYTES * (H * len(at) + (C.CONTEXT if deferred else 0))
            elif AUDIT["mode"] == "nested":
                ca = nested_audit_cost(U, R, depth_of, k, executed)
                if ca <= Bmax - ci:
                    out["c_aud"][i] = ca
                    held += FLOAT_BYTES * H * len(executed)
                else:
                    out["c_rep"][i] = ca + U["ctx_copy"]
                    out["fallback"][i] = True
                    held += FLOAT_BYTES * C.CONTEXT
                out["c_routes"][i] += ca
            else:  # offload: asynchronous; device pays serialisation + airtime only
                out["c_rep"][i] = U["ctx_copy"] + AUDIT["dev_cost"]
                out["c_server"][i] = sum(costs[j] for j in executed)
                out["up_bytes"][i] = AUDIT["up_bytes"]
                held += FLOAT_BYTES * H * len(executed)
            lat += out["c_aud"][i]
            out["audited"][i] = True
            out["observed"][i, executed] = True
            pending.append((i + k_path, i, robs))
        out["lat"][i] = lat
        if schedule == "random":
            if audit == "all":
                out["pi"][i, :] = p
            elif k != K - 1:
                out["pi"][i, :] = 0.0
                out["pi"][i, K - 1] = p
            else:
                out["pi"][i, :] = p / (K - 1)
            out["pi"][i, k] = 1.0
    out["store_bytes"] = held * k_path / n
    return out


def run_ipw_select(S, R, U, depth_of, eps, p, delay, coins, window=500):
    """Context-free route selection from sliding-window inverse-propensity-weighted route losses
    (ledger-style limited-feedback baseline): cheapest route with est_r <= (1+eps) * est_full."""
    n, H, K = S.n, S.H, len(R)
    out = empty_out(n, H, K)
    _, k_path = S.lags(delay)
    costs = [route_cost(U, r, depth_of) for r in R]
    Bmax = hard_limit(U, R, depth_of)
    contrib = np.zeros((n, K))
    arrived = deque()
    sums = np.zeros(K)
    pending = deque()
    held = 0.0
    route_losses = np.stack([S.loss[r] for r in R], 1)
    for i in range(n):
        while pending and pending[0][0] <= i:
            _, j = pending.popleft()
            obs = np.nonzero(out["observed"][j])[0]
            ops.ipw_update(sums, obs, route_losses[j, obs], out["pi"][j, obs])
            contrib[j, obs] = route_losses[j, obs] / out["pi"][j, obs]
            arrived.append(j)
            if len(arrived) > window:
                old = arrived.popleft()
                sums -= contrib[old]
            out["c_upd"][i] += len(obs) * (U["ipw_update"] + U["path_loss"])
        k = K - 1
        if arrived:
            est = sums / len(arrived)
            for r in range(K - 1):
                if est[r] <= (1 + eps) * est[K - 1]:
                    k = r
                    break
        out["route"][i] = k
        out["yhat"][i] = S.preds[R[k]][i]
        ci = U["scale"] + U["router_decide"] + costs[k]
        out["c_inf"][i] = ci
        out["c_routes"][i] = costs[k]
        out["observed"][i, k] = True
        out["pi"][i, :] = p
        out["pi"][i, k] = 1.0
        lat = ci
        if p > 0 and coins[i] < p:
            at, deferred = _audit_split(U, R, depth_of, k, Bmax - ci)
            out["c_aud"][i] = sum(costs[j] for j in at)
            out["c_rep"][i] = sum(costs[j] + U["ctx_copy"] for j in deferred)
            out["fallback"][i] = len(deferred) > 0
            out["c_routes"][i] += sum(costs[j] for j in at) + sum(costs[j] for j in deferred)
            lat += out["c_aud"][i]
            out["audited"][i] = True
            out["observed"][i, :] = True
            held += FLOAT_BYTES * (H * len(at) + (C.CONTEXT if deferred else 0))
        pending.append((i + k_path, i))
        out["lat"][i] = lat
    out["store_bytes"] = held * k_path / n
    return out


def run_ph_fallback(S, rname, R, U, depth_of, delay, hold=500):
    """Static route + Page-Hinkley detector on the arrived issued path loss; on an alarm, serve the
    full route for `hold` origins, then return to the static route and re-arm (untuned constants)."""
    n, H, K = S.n, S.H, len(R)
    out = empty_out(n, H, K)
    _, k_path = S.lags(delay)
    ph = ops.PageHinkley()
    until = -1
    issued = np.zeros(n)
    cs, cf = route_cost(U, rname, depth_of), route_cost(U, R[-1], depth_of)
    for i in range(n):
        j = i - k_path
        if j >= 0:
            out["c_upd"][i] = U["ph_update"] + U["path_loss"]
            if ph.update(issued[j]) and i >= until:
                until = i + hold
                ph.reset()
        r = R[-1] if i < until else rname
        out["fallback"][i] = i < until
        out["yhat"][i] = S.preds[r][i]
        issued[i] = S.loss[r][i]
        c = cf if i < until else cs
        out["c_inf"][i] = U["scale"] + c
        out["c_routes"][i] = c
        out["lat"][i] = U["scale"] + c
        out["route"][i] = K - 1 if i < until else (R.index(rname) if rname in R else -1)
    out["store_bytes"] = 0.0
    return out


def run_small_rls(S, U, delay, lam=0.999):
    """Small model + per-horizon RLS residual corrector, updated as each h-step target arrives."""
    n, H = S.n, S.H
    out = empty_out(n, H, 1)
    k_h, k_path = S.lags(delay)
    rc = ops.RLSCorrector(H, lam=lam)
    ys = S.preds["small"]
    last = S.X[:, -1]
    hs_all = np.arange(H)
    for i in range(n):
        js = i - k_h
        ok = js >= 0
        if ok.any():
            hs = hs_all[ok]
            jj = js[ok]
            rc.update(hs, ys[jj, hs], last[jj], S.Y[jj, hs])
            out["c_upd"][i] = U["rlsc_update"]
        out["yhat"][i] = rc.predict(ys[i], last[i])
        out["c_inf"][i] = U["scale"] + U["route_small"] + U["rlsc_predict"]
        out["c_routes"][i] = U["route_small"]
    out["lat"] = out["c_inf"].copy()
    out["store_bytes"] = 0.0
    return out


# ------------------------------------------------------------------------------------------
# Calibration of the ISSUED stream (no audits needed) and audit-fed variants
# ------------------------------------------------------------------------------------------
def calibrate(S, yhat, delay, kind, params, U, route=None, observed=None, R=None):
    n, H = S.n, S.H
    k_h, k_path = S.lags(delay)
    half = np.zeros((n, H))
    inf = np.zeros((n, H), bool)
    empty = np.zeros((n, H), bool)
    c_cal = np.zeros(n)
    lat = np.zeros(n)
    hs_all = np.arange(H)
    resid = np.abs(S.Y - yhat)
    score = resid / S.sig[:, None]
    state_bytes = 0
    if kind == "qt":
        cal = ops.QT(params["q0"], params["gamma"] * params["q0"])
        state_bytes = 2 * H * FLOAT_BYTES
        for i in range(n):
            js = i - k_h
            ok = js >= 0
            if ok.any():
                hs, jj = hs_all[ok], js[ok]
                cal.update(hs, (resid[jj, hs] > half[jj, hs]).astype(float))
            half[i], _ = cal.issue(S.sig[i])
        c_cal[:] = U["qt_issue"] + U["qt_update"]
        lat[:] = U["qt_issue"]
    elif kind == "aci":
        cal = ops.ACI(H, params["gamma"], params["init_scores"])
        state_bytes = (C.ACI_WINDOW + 1) * H * FLOAT_BYTES
        for i in range(n):
            js = i - k_h
            ok = js >= 0
            if ok.any():
                hs, jj = hs_all[ok], js[ok]
                err = np.where(inf[jj, hs], 0.0, np.where(empty[jj, hs], 1.0,
                                                          (resid[jj, hs] > half[jj, hs]).astype(float)))
                cal.update(hs, err, score[jj, hs])
            h_i, inf_i = cal.issue(S.sig[i])
            empty[i] = h_i < 0
            half[i] = np.maximum(h_i, 0.0)
            inf[i] = inf_i
        c_cal[:] = U["aci_issue"] + U["aci_update"]
        lat[:] = U["aci_issue"]
    elif kind == "split":
        half = params["q_split"][None, :] * S.sig[:, None]
        c_cal[:] = U["qt_issue"]
        lat[:] = U["qt_issue"]
        state_bytes = H * FLOAT_BYTES
    elif kind == "routeqt":
        # one tracker per route; route r's tracker learns from errors of route r's own forecasts,
        # which exist only when r was chosen or audited (versioned q stored at the origin).
        K = len(R)
        q = np.tile(params["q0"], (K, 1))
        eta = params["gamma"] * params["q0"]
        qhist = np.zeros((n, K, H))
        res_r = [np.abs(S.Y - S.preds[r]) for r in R]
        n_upd = np.zeros(n)
        for i in range(n):
            js = i - k_h
            ok = js >= 0
            if ok.any():
                hs, jj = hs_all[ok], js[ok]
                for r in range(K):
                    m = observed[jj, r]
                    if m.any():
                        h2, j2 = hs[m], jj[m]
                        err = (res_r[r][j2, h2] > np.maximum(qhist[j2, r, h2], 0) * S.sig[j2]).astype(float)
                        q[r, h2] += eta[h2] * (err - C.ALPHA)
                        n_upd[i] += 1
            qhist[i] = q
            half[i] = np.maximum(q[route[i]], 0) * S.sig[i]
        c_cal[:] = U["qt_issue"] + n_upd * U["qt_update"]
        lat[:] = U["qt_issue"]
        state_bytes = 2 * K * H * FLOAT_BYTES
    elif kind == "pathqt":
        cal = ops.PathQT(params["qstart"], params["gamma"], params["q0"])
        for i in range(n):
            j = i - k_path
            if j >= 0:
                err = float((resid[j] > half[j]).any())
                cal.update(err)
            half[i], _ = cal.issue(S.sig[i])
        c_cal[:] = U["pathqt_issue"] + U["pathqt_update"]
        lat[:] = U["pathqt_issue"]
        state_bytes = (H + 2) * FLOAT_BYTES
    else:
        raise ValueError(kind)
    issued_bytes = k_path * 3 * H * FLOAT_BYTES  # pending issued forecasts + intervals for scoring
    return dict(half=half, inf=inf, empty=empty, c_cal=c_cal, lat_cal=lat,
                cal_bytes=state_bytes + issued_bytes)


# ------------------------------------------------------------------------------------------
def metrics(S, yhat, cal, roll=None):
    a = C.ALPHA
    Y = S.Y
    lo = yhat - cal["half"]
    hi = yhat + cal["half"]
    lo = np.where(cal["inf"], S.fd[0], lo)
    hi = np.where(cal["inf"], S.fd[1], hi)
    cover = (Y >= lo) & (Y <= hi) & ~cal["empty"]
    IS = (hi - lo) + (2 / a) * np.maximum(lo - Y, 0) + (2 / a) * np.maximum(Y - hi, 0)
    ae = np.abs(Y - yhat) / S.scale
    per = dict(loss=ae.mean(1), is_=(IS / S.scale).mean(1), cov=cover.mean(1),
               joint=cover.all(1).astype(float), width=((hi - lo) / S.scale).mean(1))
    m = dict(mase=float(ae.mean()), iscore=float(per["is_"].mean()), coverage=float(cover.mean()),
             joint_cov=float(per["joint"].mean()), width=float(per["width"].mean()),
             inf_freq=float(cal["inf"].mean()), empty_freq=float(cal["empty"].mean()))
    if roll is not None and S.cp is not None:
        Wr, psi = roll
        idx = np.nonzero(S.orig >= S.cp)[0]
        c = per["cov"]
        if len(idx) > Wr:
            post = c[idx[0]:]
            rc = np.convolve(post, np.ones(Wr) / Wr, mode="valid")
            m["post_min_roll_cov"] = float(rc[: max(1, 4 * Wr)].min())
            thr = (1 - a) - psi
            low = np.nonzero(rc < thr)[0]
            if len(low) == 0:
                m["recovery_origins"] = 0.0  # rolling coverage never left the validation band
            else:
                ok = np.nonzero(rc[low[0]:] >= thr)[0]
                m["recovery_origins"] = float(low[0] + ok[0] + Wr) if len(ok) else float(len(post))
            m["post_cov"] = float(post[: 4 * Wr].mean())
    return m, per
