"""Per-origin operations of the online protocol.

These are the exact functions the simulator calls at every origin (router features/decisions,
calibrator issue/update, RLS updates, IPW bookkeeping). bench.py times each of them at batch size 1
on one CPU thread; the cost ledger charges those measured unit costs. Route forwards are timed in
bench.py with the real torch models at batch size 1.
"""
import numpy as np

import config as C

N_FEAT = 7


# ---------------- router features (context only, causal) ----------------
def features_one(x, season, t):
    """x: context (L,), season: int, t: absolute time index of the origin."""
    d = np.abs(np.diff(x[-C.SCALE_WIN - 1:]))
    sig = d.mean() + 1e-3
    sd = x.std() + 1e-3
    m = min(season, len(x) // 2)
    sdiff = np.abs(x[-m:] - x[-2 * m:-m]).mean() + 1e-3
    ph = 2 * np.pi * (t % season) / season
    return np.array([1.0, np.log(sig), np.log(sd), (x[-24:].mean() - x.mean()) / sd,
                     np.log(sdiff / sig), np.sin(ph), np.cos(ph)]), sig


def features_batch(X, season, orig):
    F = np.empty((len(X), N_FEAT))
    sig = np.empty(len(X))
    for i in range(len(X)):
        F[i], sig[i] = features_one(X[i], season, orig[i])
    return F, sig


def standardize(F, mu, sd):
    G = (F - mu) / sd
    G[:, 0] = 1.0
    return G


# ---------------- router decision and online RLS ----------------
def router_decide(phi, W, eps, order):
    """W: (K-1, F) gap predictors for non-reference routes listed in 'order' (cheapest first).
    Returns index into order of the first route whose predicted gap <= eps, else len(order)."""
    g = W @ phi
    for k in range(len(order)):
        if g[k] <= eps:
            return k
    return len(order)


def rls_update(w, P, x, y, lam):
    Px = P @ x
    k = Px / (lam + x @ Px)
    w = w + k * (y - x @ w)
    P = (P - np.outer(k, Px)) / lam
    return w, P


def ridge(X, y, lam=1.0):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y), np.linalg.inv(A)


def cascade_decide(phi, w, tau):
    return float(w @ phi) > tau


# ---------------- calibrators (vectorised over horizons h=1..H) ----------------
class QT:
    """Delayed quantile tracker on normalised scores s=|y-yhat|/sigma (Angelopoulos et al. 2023
    style P-control): q_h <- q_h + eta_h (err - alpha) when the (origin, h) error arrives."""

    def __init__(self, q0, eta, alpha=C.ALPHA):
        self.q = q0.copy()
        self.eta = eta
        self.alpha = alpha

    def issue(self, sig):
        return np.maximum(self.q, 0.0) * sig, None

    def update(self, hs, errs):
        self.q[hs] += self.eta[hs] * (errs - self.alpha)


class ACI:
    """Delayed ACI (Gibbs & Candes 2021) with the empirical (1-alpha_t) quantile of the last W
    arrived scores per horizon. alpha_t<=0 -> infinite interval; alpha_t>=1 -> empty interval."""

    def __init__(self, H, gamma, init_scores, alpha=C.ALPHA, W=C.ACI_WINDOW):
        self.a = np.full(H, alpha)
        self.gamma = gamma
        self.alpha = alpha
        self.W = W
        self.buf = np.empty((W, H))
        n0 = min(W, len(init_scores))
        self.buf[:n0] = init_scores[-n0:]
        self.n = np.full(H, n0)
        self.ptr = np.full(H, n0 % W)

    def issue(self, sig):
        H = len(self.a)
        n = int(self.n.min())
        srt = np.sort(self.buf[:n], axis=0)
        lvl = np.clip(1 - self.a, 0, 1)
        k = np.clip(np.ceil(lvl * (n + 1)).astype(int) - 1, 0, n - 1)
        q = srt[k, np.arange(H)]
        inf = self.a <= 0
        empty = self.a >= 1
        half = q * sig
        half[empty] = -1.0  # empty set marker
        return half, inf

    def update(self, hs, errs, scores):
        self.a[hs] += self.gamma * (self.alpha - errs)
        fin = np.isfinite(scores)
        hh = hs[fin]
        self.buf[self.ptr[hh], hh] = scores[fin]
        self.ptr[hh] = (self.ptr[hh] + 1) % self.W
        self.n[hh] = np.minimum(self.n[hh] + 1, self.W)


class PathQT:
    """Joint-path calibrator: one tracked quantile q on the path score max_h s_h / c_h."""

    def __init__(self, q0, eta, c, alpha=C.ALPHA):
        self.q, self.eta, self.c, self.alpha = q0, eta, c, alpha

    def issue(self, sig):
        return max(self.q, 0.0) * self.c * sig, None

    def update(self, err):
        self.q += self.eta * (err - self.alpha)


# ---------------- small-model RLS residual corrector (ELF-inspired lightweight adaptation) ----
class RLSCorrector:
    """Per-horizon RLS on features [yhat_small_h, last value, 1] with forgetting lam.
    Coefficients are versioned: a faithful replay must use the version in force at the origin."""

    def __init__(self, H, lam=0.999, delta=10.0):
        self.w = np.tile(np.array([1.0, 0.0, 0.0]), (H, 1))
        self.P = np.tile(np.eye(3) * delta, (H, 1, 1))
        self.lam = lam

    def predict(self, yhat, last):
        return self.w[:, 0] * yhat + self.w[:, 1] * last + self.w[:, 2]

    def update(self, hs, yh, last, y):
        X = np.stack([yh, last, np.ones_like(yh)], axis=1)
        P = self.P[hs]
        Px = np.einsum("hij,hj->hi", P, X)
        den = self.lam + np.einsum("hi,hi->h", X, Px)
        k = Px / den[:, None]
        err = y - np.einsum("hi,hi->h", X, self.w[hs])
        self.w[hs] += k * err[:, None]
        self.P[hs] = (P - np.einsum("hi,hj->hij", k, Px)) / self.lam


# ---------------- IPW route-error dashboard ----------------
def ipw_update(acc, r_obs, losses, pis):
    """acc: (K,) running sums of O*l/pi; r_obs: indices observed; losses/pis aligned."""
    acc[r_obs] += losses / pis
    return acc


def ctx_copy(x):
    return x.copy()


class LogRing:
    """Protocol log: per origin the issued forecast, interval half-width, model version, route and
    audit probability, written into a preallocated ring buffer (revision R5: timed, reported separately)."""

    def __init__(self, H, n=4096):
        self.buf = np.zeros((n, 2 * H + 3), np.float32)
        self.i = 0
        self.H = H

    def write(self, yhat, half, version, route, prob):
        row = self.buf[self.i % len(self.buf)]
        row[:self.H] = yhat
        row[self.H:2 * self.H] = half
        row[2 * self.H:] = (version, route, prob)
        self.i += 1


# ---------------- causal local scale (used by every method's interval) ----------------
def scale_one(x):
    """sigma-hat: mean absolute first difference over the last SCALE_WIN points (same as features_one)."""
    return np.abs(np.diff(x[-C.SCALE_WIN - 1:])).mean() + 1e-3


# ---------------- drift-triggered fallback baseline ----------------
class PageHinkley:
    """Page-Hinkley test for an increase in the (arrived) issued path loss. Untuned, a-priori
    constants relative to the warm-up mean loss: delta = 0.1*ref, lambda = 20*ref."""

    def __init__(self, warm=100, delta=0.1, lam=20.0):
        self.warm, self.delta, self.lam = warm, delta, lam
        self.reset()

    def reset(self):
        self.n, self.mean, self.cum, self.mincum, self.ref = 0, 0.0, 0.0, 0.0, None

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n
        if self.n < self.warm:
            return False
        if self.ref is None:
            self.ref = max(self.mean, 1e-6)
        self.cum += x - self.mean - self.delta * self.ref
        self.mincum = min(self.mincum, self.cum)
        return (self.cum - self.mincum) > self.lam * self.ref
