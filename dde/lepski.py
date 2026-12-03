"""The adaptive (Lepski) selection of the window, against the oracle.

For each candidate log-length L the tolerance tau(L) is computed, and the adaptive
choice is the largest L with tau(L) <= 2 min_{L' < L} tau(L'); the oracle is the
minimum of tau over L.  The ratio adaptive / oracle is the quantity of the oracle
inequality of the paper.
"""
import json
import os

import numpy as np
from scipy.stats import norm

DELTA = 0.1
A = 1.0
SEEDS = 4
NS = (4000, 16000, 64000, 256000)
LS = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.6)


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


def tau_curve(d, N):
    ds = np.sort(d)
    radii = np.geomspace(ds[max(1, N // 1000)], ds[min(int(0.6 * N), N - 1)], 160)
    cnt = np.array([(ds <= r).sum() for r in radii])
    m = cnt / float(N)
    ok = (cnt >= 10) & (m < 1.0)
    r, m = radii[ok], m[ok]
    if len(r) < 20:
        return {}
    u, y = np.log(r), np.log(m)
    zq = float(norm.ppf(1.0 - DELTA / (2.0 * len(r))))
    eta = np.maximum(zq * np.sqrt((1.0 - m) / (N * m)), 1e-12)
    out = {}
    for L in LS:
        best = None
        for i in range(len(u)):
            j = int(np.searchsorted(u, u[i] + L))
            if j >= len(u) or abs((u[j] - u[i]) - L) > 0.4:
                continue
            uw, yw, ew = u[i:j + 1], y[i:j + 1], eta[i:j + 1]
            w = 1.0 / ew ** 2
            M = np.vstack([uw, np.ones_like(uw)]).T
            W = np.diag(w)
            c = np.linalg.solve(M.T @ W @ M, M.T @ W @ yw)
            dhat = float(np.max(np.abs(yw - M @ c)))
            t = 2.0 * A * (dhat + 2.0 * float(np.max(ew)))
            if best is None or t < best:
                best = t
        if best is not None:
            out[L] = best
    return out


def lepski(curve, factor=2.0):
    """The largest L whose tolerance is within factor of the best smaller L."""
    out = None
    best_so_far = np.inf
    for L in sorted(curve):
        t = curve[L]
        if t <= factor * best_so_far:
            out = t
        best_so_far = min(best_so_far, t)
    return out


def main():
    rows = []
    for N in NS:
        for name in ("torus", "sphere", "logweight", "sqdiag"):
            ad, orc, ratio = [], [], []
            for sd in range(SEEDS):
                rng = np.random.default_rng(400 + sd)
                P = {"torus": s_torus, "sphere": s_sphere,
                     "logweight": s_logweight, "sqdiag": s_sqdiag}[name](N, rng)
                c = tau_curve(dist(name, P, centre(name, P)), N)
                if not c:
                    continue
                a = lepski(c)
                o = min(c.values())
                if a and o:
                    ad.append(a); orc.append(o); ratio.append(a / o)
            if ratio:
                rows.append(dict(N=N, space=name, adaptive=float(np.mean(ad)),
                                 oracle=float(np.mean(orc)), ratio=float(np.mean(ratio))))
                print(f"N={N:6d} {name:10s} adaptive={np.mean(ad):.4f} "
                      f"oracle={np.mean(orc):.4f} ratio={np.mean(ratio):.3f}", flush=True)
    rr = [r["ratio"] for r in rows]
    print(f"\nratio adaptive/oracle: mean {np.mean(rr):.3f} max {np.max(rr):.3f} min {np.min(rr):.3f}")
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "dde_lepski.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
