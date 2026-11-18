"""One table for the new collection: readings, band, spread, and the quantities which amplify an error."""
import os, sys, json, glob
sys.path.insert(0, r"E:\code\paper011\experiments")
import numpy as np
import class_law as C

SETS = r"E:\code\paper011\data\sets"

def readings5(X):
    X, _ = C.dedup(X)
    D = C.sorted_dist(X)
    n = len(X)
    out = {}
    d1, d2 = D[:, 0], D[:, 1]
    ok = d1 > 0
    mu = np.sort(d2[ok] / d1[ok])
    m = len(mu)
    F = np.arange(1, m + 1) / m
    keep = (F > 0.02) & (F < 0.98)
    out["twonn"] = float(np.polyfit(np.log(mu[keep]), -np.log(1 - F[keep]), 1)[0]) if keep.sum() > 10 else float("nan")
    for k in (5, 10, 20):
        r = D[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(r[:, k - 1:k] / r[:, 0:k - 1])
        v = (k - 1) / lg.sum(1)
        v = v[np.isfinite(v)]
        out[f"mle{k}"] = float(np.mean(v)) if len(v) else float("nan")
    nn = D[:, 0][D[:, 0] > 0]
    r_lo, r_hi = np.quantile(nn, 0.20), np.quantile(nn, 0.95)
    if r_hi > r_lo > 0:
        rows = np.arange(n)[::5]
        rs = np.logspace(np.log10(r_lo), np.log10(r_hi), 8)
        Cc = np.stack([(D[rows] <= r).sum(1) for r in rs]).astype(float)
        c = np.median(Cc, axis=1)
        ok2 = c > 0
        out["corr"] = float(np.polyfit(np.log(rs[ok2]), np.log(c[ok2]), 1)[0]) if ok2.sum() >= 3 else float("nan")
    else:
        out["corr"] = float("nan")
    for k in out:
        if not np.isfinite(out[k]) or not (0.3 <= out[k] <= 80):
            out[k] = float("nan")
    return out, D, n

def band_and_kappa(D, n, max_frac=0.2, core=0.3, min_q10=8, scales=10):
    nn = D[:, 0]
    pos = nn[nn > 0]
    thr = np.quantile(pos, core)
    rows = np.where(nn <= thr)[0]
    if len(rows) > 120:
        rows = rows[np.linspace(0, len(rows) - 1, 120).astype(int)]
    r_nn = float(np.median(pos))
    r_sat = float(np.median(D[rows, int(max_frac * (n - 2))]))
    ratio = r_sat / max(r_nn, 1e-12)
    if not (r_sat > 1.5 * r_nn):
        return dict(band=float(ratio), kappa=float("nan"), Delta=float("nan"), no_band=True)
    rs = np.logspace(np.log10(r_nn), np.log10(r_sat), scales)
    Cc = np.stack([(D[rows] <= r).sum(1) for r in rs]).astype(float)
    q10 = np.quantile(Cc, 0.10, axis=1); q50 = np.median(Cc, axis=1); q90 = np.quantile(Cc, 0.90, axis=1)
    ok = (q10 >= min_q10) & (q50 <= max_frac * n) & (q50 > 0)
    if ok.sum() < 3:
        return dict(band=float(ratio), kappa=float("nan"), Delta=float("nan"), no_band=True)
    loc = np.diff(np.log(q50[ok])) / np.diff(np.log(rs[ok]))
    return dict(band=float(ratio), kappa=float((q90[ok] / q10[ok]).max()),
                Delta=float(loc.max() - loc.min()), no_band=False)

def retained(X, r):
    Z = X - X.mean(0)
    w = np.clip(np.linalg.eigvalsh(Z.T @ Z / max(1, len(Z) - 1))[::-1], 0, None)
    return float(w[:r].sum() / w.sum()) if w.sum() > 0 else float("nan")

rows = []
for path in sorted(glob.glob(os.path.join(SETS, "*.npz"))):
    name = os.path.basename(path)[:-4]
    d = np.load(path)
    X, y = d["X"], d["y"]
    if len(X) < 400:
        continue
    rng = np.random.default_rng(0)
    if len(X) > 1500:
        s = rng.choice(len(X), 1500, replace=False)
        X, y = X[s], y[s]
    X = C.std(X)
    rd, D, n = readings5(X)
    vals = np.array([v for v in rd.values() if np.isfinite(v)])
    if len(vals) < 3:
        continue
    med = float(np.median(vals))
    bk = band_and_kappa(D, n)
    rs = [int(max(1, round(v))) for v in vals]
    rv = [retained(X, r) for r in rs]
    b = [0.01 ** (-v) for v in vals]
    rows.append(dict(name=name, n=int(n), dim=int(X.shape[1]), classes=int(len(set(y.tolist()))),
                     readings={k: (None if not np.isfinite(v) else float(v)) for k, v in rd.items()},
                     median=med, spread=float((vals.max() - vals.min()) / med),
                     rv_gap=float(max(rv) - min(rv)),
                     budget_ratio=float(max(b) / min(b)), **bk))
    print(f"{name:16s} n={n:5d} dim={X.shape[1]:4d} med={med:6.2f} spread={rows[-1]['spread']:5.2f} "
          f"band={bk['band']:6.2f} kappa={bk['kappa']:6.2f} rv_gap={rows[-1]['rv_gap']:.3f} "
          f"budget={rows[-1]['budget_ratio']:.1e}", flush=True)

json.dump(rows, open(r"E:\code\paper011\experiments\table_new.json", "w"), indent=1, default=float)
print("\nsaved", len(rows))
