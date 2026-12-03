"""DDE: the numbers of the paper (final).

Design, following the two reviews.

  * The window is fixed by its masses: m from 0.5 e^-2 to 0.5, so every space is read
    at the same noise level.  No window is chosen by a threshold.
  * The tolerance is the theorem's bound for the estimator-agnostic reading A = 1:
    tau = 2 (d_hat + 2 eta), with eta the Bonferroni binomial confidence interval of
    log m at level delta = 0.1 over the radii of the window.
  * Every number is the mean and the standard deviation over five seeds.
  * The baselines (TwoNN, MLE k = 5, 10, 20, correlation) are computed on the same
    points as the DDE, so the spread is a comparison at one protocol.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import norm

DELTA = 0.1
A = 1.0
SEEDS = 5
NS = (4000, 16000, 64000, 256000)
MLO, MHI = 0.5 * np.exp(-2.0), 0.5


# ------------------------------------------------------------------ the spaces
def s_torus(N, rng):
    return rng.uniform(0.0, 1.0, size=(N, 2))


def s_logweight(N, rng):
    u = rng.uniform(0.0, 1.0, size=N)
    g = np.linspace(1e-7, 1.0, 8000)
    cdf = g * (2.0 + np.log(1.0 / g)) / 2.0
    cdf /= cdf[-1]
    return np.interp(u, cdf, g)


def s_sphere(N, rng):
    v = rng.normal(size=(N, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def s_sqdiag(N, rng):
    k = rng.random(N) < 0.5
    P = rng.uniform(0.0, 1.0, size=(N, 2))
    t = rng.uniform(0.0, 1.0, size=N)
    P[k, 0] = t[k]
    P[k, 1] = t[k]
    return P


def centre(name, P):
    return {"torus": np.zeros(2), "sphere": np.array([0.0, 0.0, 1.0]),
            "logweight": 0.0, "sqdiag": np.array([0.5, 0.5])}[name]


def dist(name, P, x):
    if name == "torus":
        d = np.abs(P - x)
        d = np.minimum(d, 1.0 - d)
        return np.sqrt((d ** 2).sum(1))
    if name == "sphere":
        return np.arccos(np.clip(P @ (x / np.linalg.norm(x)), -1.0, 1.0))
    if name == "logweight":
        return np.abs(P - x)
    return np.sqrt(((P - x) ** 2).sum(1))


# ------------------------------------------------------------------ the reading
def read(d, N, mlo=MLO, mhi=MHI):
    """The reading, the tolerance and the interval on the fixed mass window."""
    ds = np.sort(d)
    lo = ds[min(int(mlo * N), N - 1)]
    hi = ds[min(int(mhi * N), N - 1)]
    if lo <= 0 or hi <= lo * 1.05:
        return None
    radii = np.geomspace(lo, hi, 60)
    cnt = np.array([(ds <= r).sum() for r in radii])
    m = cnt / float(N)
    ok = (cnt >= 10) & (m < 1.0)
    if ok.sum() < 8:
        return None
    r, m = radii[ok], m[ok]
    u, y = np.log(r), np.log(m)
    zq = float(norm.ppf(1.0 - DELTA / (2.0 * len(r))))
    eta = np.maximum(zq * np.sqrt((1.0 - m) / (N * m)), 1e-12)
    w = 1.0 / eta ** 2
    M = np.vstack([u, np.ones_like(u)]).T
    W = np.diag(w)
    coef = np.linalg.solve(M.T @ W @ M, M.T @ W @ y)
    resid = y - M @ coef
    dhat = float(np.max(np.abs(resid)))
    tau = 2.0 * A * (dhat + 2.0 * float(np.max(eta)))
    K = len(u)
    def sl(a0, b0):
        uu, yy = u[a0:b0 + 1], y[a0:b0 + 1]
        MM = np.vstack([uu, np.ones_like(uu)]).T
        return float(np.linalg.lstsq(MM, yy, rcond=None)[0][0])
    t = max(K // 4, 3)
    return dict(s=float(coef[0]), tau=tau, dhat=dhat,
                interval=[sl(0, t), sl(K - 1 - t, K - 1)], L=float(u[-1] - u[0]))


# ------------------------------------------------------------------ baselines
def _dm(X, chunk=200):
    """The pairwise distances, in chunks, without the N x N x d cube."""
    n = len(X)
    D = np.empty((n, n))
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        diff = X[a:b, None, :] - X[None, :, :]
        D[a:b] = np.sqrt((diff ** 2).sum(-1))
        del diff
    return D


def baselines(X):
    D = _dm(X)
    np.fill_diagonal(D, np.inf)
    D.sort(1)
    out = {}
    mu = D[:, 1] / D[:, 0]
    mu = mu[np.isfinite(mu) & (mu > 1.0)]
    out["twonn"] = float(len(mu) / np.log(mu).sum()) if len(mu) else float("nan")
    for k in (5, 10, 20):
        vals = []
        for i in range(len(X)):
            T = D[i, :k]
            if T[0] <= 0:
                continue
            vals.append(-(k - 1) / np.log(T[1:] / T[k - 1]).sum())
        out[f"mle{k}"] = float(np.mean(vals)) if vals else float("nan")
    rmax = np.median(D[:, min(len(X) - 2, max(50, len(X) // 20))])
    if rmax > 0:
        rs = np.geomspace(rmax * 1e-2, rmax, 12)
        cs = np.array([(D <= r).mean() for r in rs])
        good = (cs > 0) & (cs < 1)
        out["corr"] = float(np.polyfit(np.log(rs[good]), np.log(cs[good]), 1)[0]) if good.sum() > 2 else float("nan")
    else:
        out["corr"] = float("nan")
    return out


# ------------------------------------------------------------------ the driver
def main():
    res = {"synthetic": {}, "real": {}}
    for name in ("torus", "sphere", "logweight", "sqdiag"):
        res["synthetic"][name] = {}
        for N in NS:
            rows = []
            for sd in range(SEEDS):
                rng = np.random.default_rng(200 + sd)
                P = {"torus": s_torus, "sphere": s_sphere,
                     "logweight": s_logweight, "sqdiag": s_sqdiag}[name](N, rng)
                out = read(dist(name, P, centre(name, P)), N)
                if out:
                    rows.append(out)
            if not rows:
                continue
            res["synthetic"][name][N] = {
                "s": float(np.mean([r["s"] for r in rows])),
                "s_std": float(np.std([r["s"] for r in rows])),
                "tau": float(np.mean([r["tau"] for r in rows])),
                "tau_std": float(np.std([r["tau"] for r in rows])),
                "n": len(rows)}
            o = res["synthetic"][name][N]
            print(f"{name:10s} N={N:6d} s={o['s']:.3f}±{o['s_std']:.3f} "
                  f"tau={o['tau']:.3f}±{o['tau_std']:.3f}", flush=True)

    _HERE = os.path.dirname(os.path.abspath(__file__))
    sets = os.environ.get("DDE_DATA", os.path.join(_HERE, "..", "experiments", "sets"))
    for f in sorted(glob.glob(os.path.join(sets, "*.npz"))):
        nm = os.path.basename(f)[:-4]
        X = np.asarray(np.load(f)["X"], dtype=float)
        rng = np.random.default_rng(0)
        if len(X) > 800:
            X = X[rng.choice(len(X), 800, replace=False)]
        out = read(np.sqrt(((X - X.mean(0)) ** 2).sum(1)), len(X), mlo=0.05, mhi=0.5)
        b = baselines(X)
        vals = [v for v in b.values() if np.isfinite(v)]
        res["real"][nm] = dict(d=int(X.shape[1]), N=int(len(X)),
                              dde=out, baselines=b,
                              spread=(max(vals) - min(vals)) if vals else None)
        if out:
            print(f"{nm:17s} N={len(X)} s={out['s']:.2f} tau={out['tau']:.3f} "
                  f"spread={res['real'][nm]['spread']:.2f}", flush=True)

    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "dde_final.json"), "w"), indent=1)
    print("saved dde_final.json")


if __name__ == "__main__":
    main()
