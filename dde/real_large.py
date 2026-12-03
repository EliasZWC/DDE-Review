"""The real data at the largest sample the set allows, with the Lepski window.

The question the reviewer asks is whether the certificate ever fires on real data.
The low-dimensional sets with enough points are the candidates: for each set the
algorithm is run at N = min(20000, n) and the window is chosen by the Lepski rule.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import norm

DELTA = 0.1
A = 1.0
SEEDS = 5
LS = (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5)


def tau_windows(d, N):
    ds = np.sort(d)
    radii = np.geomspace(ds[max(1, N // 2000)], ds[min(int(0.6 * N), N - 1)], 160)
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
        best, bests = None, None
        for i in range(len(u)):
            j = int(np.searchsorted(u, u[i] + L))
            if j >= len(u) or abs((u[j] - u[i]) - L) > 0.35:
                continue
            uw, yw, ew = u[i:j + 1], y[i:j + 1], eta[i:j + 1]
            w = 1.0 / ew ** 2
            M = np.vstack([uw, np.ones_like(uw)]).T
            W = np.diag(w)
            c = np.linalg.solve(M.T @ W @ M, M.T @ W @ yw)
            dhat = float(np.max(np.abs(yw - M @ c)))
            t = 2.0 * A * (dhat + 2.0 * float(np.max(ew)))
            if best is None or t < best:
                k = j - i
                third = max(k // 3, 1)
                def sl(a0, b0):
                    uw2, yw2 = uw[a0:a0 + b0 + 1], yw[a0:a0 + b0 + 1]
                    MM = np.vstack([uw2, np.ones_like(uw2)]).T
                    return float(np.linalg.lstsq(MM, yw2, rcond=None)[0][0])
                best, bests = t, float(c[0])
                interval = [sl(0, third), sl(k - third, k)]
        if best is not None:
            out[L] = (best, bests, interval)
    return out


def lepski(curve, factor=2.0):
    out = None
    best = np.inf
    for L in sorted(curve):
        t = curve[L][0]
        if t <= factor * best:
            out = curve[L]
        best = min(best, t)
    return out


rows = []
_HERE = os.path.dirname(os.path.abspath(__file__))
SETS = os.environ.get("DDE_DATA", os.path.join(_HERE, "..", "experiments", "sets"))
for f in sorted(glob.glob(os.path.join(SETS, "*.npz"))):
    nm = os.path.basename(f)[:-4]
    X = np.asarray(np.load(f)["X"], dtype=float)
    N = min(20000, int(0.8 * len(X)))
    ads, rds, ors, ivs = [], [], [], []
    for sd in range(SEEDS):
        rng = np.random.default_rng(1000 + sd)
        Y = X[rng.choice(len(X), N, replace=False)]
        c = Y.mean(0)
        d = np.sqrt(((Y - c) ** 2).sum(1))
        cur = tau_windows(d, len(Y))
        if not cur:
            continue
        a = lepski(cur)
        ads.append(a[0]); rds.append(a[1]); ors.append(min(v[0] for v in cur.values()))
        ivs.append(a[2])
    if not ads:
        continue
    rows.append(dict(name=nm, N=int(N), d=int(X.shape[1]),
                     adaptive=float(np.mean(ads)), adaptive_std=float(np.std(ads)),
                     reading=float(np.mean(rds)), oracle=float(np.mean(ors)),
                     interval=[float(np.mean([v[0] for v in ivs])), float(np.mean([v[1] for v in ivs]))]))
    print(f"{nm:17s} N={N:6d} d={X.shape[1]:4d} tau={np.mean(ads):.3f}"
          f"±{np.std(ads):.3f} reading={np.mean(rds):.3f} seeds={len(ads)}", flush=True)

rows.sort(key=lambda r: r["adaptive"])
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "real_large.json"), "w"), indent=1)
print("\nthe smallest adaptive tolerances:")
for r in rows[:5]:
    print(f"  {r['name']:17s} N={r['N']:6d} d={r['d']:4d} tau={r['adaptive']:.3f}")
