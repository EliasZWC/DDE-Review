"""A non-circular test of the deviation content of the band theorem.

The band is defined as the ratio of the saturation scale to the nearest neighbour scale, so its growth as N^{1/d} is an
identity of the protocol and not a prediction. What the theorem predicts, and what is testable independently, is that the
error of a local reading falls like the inverse square root of the count in the ball: the deviation of a ball mass is of
order sqrt(log(2M/delta)/(2N)), the mass is of order h(r), so the relative error is of order sqrt(log/(N h(r))) and the
reading error of order 1/sqrt(count) with count = N h(r).

For a fixed pair of ranks (k, 2k) the count in the inner ball is k, and the reading is log 2 / log(r_{2k}/r_k). Binning
the error |d_hat - d| by the count and fitting the exponent tests the deviation law, not the protocol.
"""
import json
import numpy as np

def std(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-12)

def dedup(X):
    _, idx = np.unique(np.round(X, 10), axis=0, return_index=True)
    return X[np.sort(idx)], idx

def sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 3))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)

def sierpinski(n, seed=0, levels=13):
    rng = np.random.default_rng(seed)
    v = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    idx = rng.integers(0, 3, size=(n, levels))
    pts = np.zeros((n, 2))
    for j in range(levels):
        pts = 0.5 * pts + 0.5 * v[idx[:, j]]
    return pts

def run(gen, truth, n, m_centres=120, seed=0):
    X = std(gen(n))
    X, _ = dedup(X)
    N = len(X)
    rng = np.random.default_rng(seed + 1)
    centres = rng.choice(N, min(m_centres, N), replace=False)
    D = np.sqrt(((X[centres][:, None, :] - X[None, :, :]) ** 2).sum(-1))
    D.sort(1)
    out = []
    for k in (8, 16, 32, 64, 128, 256):
        if 2 * k >= N - 1:
            continue
        r1, r2 = D[:, k], D[:, 2 * k]
        good = (r1 > 0) & (r2 > r1)
        if good.sum() < 20:
            continue
        d = np.log(2.0) / np.log(r2[good] / r1[good])
        out.append(dict(n=N, k=k, count=float(k), m_err=float(np.median(np.abs(d - truth))),
                        mean_err=float(np.mean(np.abs(d - truth)))))
    return out

rows = []
for gen, truth, name in ((sphere, 2.0, "sphere"), (sierpinski, float(np.log(3) / np.log(2)), "sierpinski")):
    for n in (1000, 2000, 4000, 8000):
        rows.extend(dict(space=name, **r) for r in run(gen, truth, n))

print(f"{'space':11s} {'N':>5s} {'k':>4s} {'median err':>10s}")
for r in rows:
    print(f"{r['space']:11s} {r['n']:5d} {r['k']:4d} {r['m_err']:10.4f}")

for name in ("sphere", "sierpinski"):
    sel = [r for r in rows if r["space"] == name]
    x = np.log([r["count"] for r in sel]); y = np.log([r["mean_err"] for r in sel])
    print(f"{name}: slope of log error on log count = {np.polyfit(x, y, 1)[0]:.2f}  (predicted -0.50)")

json.dump(rows, open(r"E:\code\paper011\experiments\deviation.json", "w"), indent=1)
print("saved")
