"""The certificate as an algorithm, on geometric spaces of known dimension.

Point clouds are sampled from four spaces whose intrinsic dimension is known: the unit sphere in three dimensions, the
embedded torus, a swiss roll and the Sierpinski triangle (dimension log 3 / log 2).  For each sample the algorithm is
run: the profile at a ladder of radii, the two readings, their defect, the resolvable band, and the verdict of a
projection to a lower dimension.  The estimators of the literature are run on the same samples for comparison.

What is measured: whether the number is recovered, whether the band follows the predicted N^{1/d}, and whether the
estimators disagree where the certificate refuses.
"""
import sys, json
sys.path.insert(0, r"E:\code\paper011\experiments")
import numpy as np
import class_law as C

def sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 3))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)

def torus(n, seed=0, R=2.0, r=0.7):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 2 * np.pi, n); v = rng.uniform(0, 2 * np.pi, n)
    return np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], 1)

def swiss(n, seed=0):
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.uniform(0, 1, n))
    h = 21.0 * rng.uniform(0, 1, n)
    return np.stack([t * np.cos(t), h, t * np.sin(t)], 1)

def sierpinski(n, seed=0, levels=12):
    rng = np.random.default_rng(seed)
    v = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    idx = rng.integers(0, 3, size=(n, levels))
    pts = np.zeros((n, 2))
    for j in range(levels):
        pts = 0.5 * pts + 0.5 * v[idx[:, j]]
    return pts

def ladder(D, fracs):
    n = D.shape[1] + 1
    vals = []
    for f in fracs:
        k = int(max(4, round(f * n)))
        if k >= D.shape[1]:
            continue
        r = D[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(r[:, k - 1:k] / r[:, 0:k - 1])
        v = (k - 1) / lg.sum(1)
        v = v[np.isfinite(v)]
        if len(v):
            vals.append(float(np.mean(v)))
    return vals

def run(X, seed=0, cap=2000):
    rng = np.random.default_rng(seed)
    if len(X) > cap:
        X = X[rng.choice(len(X), cap, replace=False)]
    X = C.std(X)
    X, _ = C.dedup(X)
    n = len(X)
    D = C.sorted_dist(X)
    fine = ladder(D, (0.01, 0.02, 0.04))
    coarse = ladder(D, (0.10, 0.20, 0.35))
    d_fine = float(np.median(fine)) if fine else float("nan")
    d_coarse = float(np.median(coarse)) if coarse else float("nan")
    defect = abs(d_fine - d_coarse)
    # the band: resolvable scale and the scale at which a ball holds a fifth of the sample
    nn = D[:, 0][D[:, 0] > 0]
    r_nn = float(np.median(nn))
    r_sat = float(np.median(D[:, int(0.2 * (n - 2))]))
    band = r_sat / max(r_nn, 1e-12)
    # the two estimators of the literature
    d1, d2 = D[:, 0], D[:, 1]
    ok = d1 > 0
    mu = np.sort(d2[ok] / d1[ok]); m = len(mu)
    F = np.arange(1, m + 1) / m
    keep = (F > 0.02) & (F < 0.98)
    twonn = float(np.polyfit(np.log(mu[keep]), -np.log(1 - F[keep]), 1)[0])
    r = D[:, :10]
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(r[:, 9:10] / r[:, 0:9])
    v = 9 / lg.sum(1); v = v[np.isfinite(v)]
    mle10 = float(np.mean(v))
    return dict(n=n, d_fine=d_fine, d_coarse=d_coarse, defect=defect, band=band,
                twonn=twonn, mle10=mle10)

spaces = [("sphere S2", sphere, 2.0), ("torus T2", torus, 2.0), ("swiss roll", swiss, 2.0),
          ("Sierpinski", sierpinski, float(np.log(3) / np.log(2)))]
out = []
print(f"{'space':12s} {'truth':>5s} {'N':>5s} {'d_fine':>6s} {'d_coarse':>8s} {'defect':>6s} {'band':>5s} {'TwoNN':>6s} {'MLE10':>6s}")
for name, gen, truth in spaces:
    for n in (500, 1000, 2000):
        r = run(gen(n))
        out.append(dict(space=name, truth=truth, **r))
        print(f"{name:12s} {truth:5.2f} {r['n']:5d} {r['d_fine']:6.2f} {r['d_coarse']:8.2f} {r['defect']:6.2f} "
              f"{r['band']:5.2f} {r['twonn']:6.2f} {r['mle10']:6.2f}", flush=True)

json.dump(out, open(r"E:\code\paper011\experiments\geometry.json", "w"), indent=1, default=float)
print("\nsaved")
