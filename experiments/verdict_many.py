"""The verdict at every change of dimension, over a broad set of real datasets.

For each dataset and each map, the definite dimension is read before and after at the same neighbourhood rank, and
the accuracy of a nearest-neighbour classifier is measured before and after.  The question is whether the verdict,
the ratio of the two readings, predicts the ratio of the two accuracies.
"""
import os, sys, json, glob
sys.path.insert(0, r"E:\code\paper011\experiments")
import numpy as np
import class_law as C

SETS = r"E:\code\paper011\data\sets"

def reading(X, fracs=(0.01, 0.02, 0.04, 0.08)):
    X, _ = C.dedup(X)
    D = C.sorted_dist(X)
    n = len(X)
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
    return float(np.median(vals)) if vals else float("nan")

def knn(Xtr, ytr, Xte, yte, k=7):
    k = int(max(1, min(k, len(Xtr))))
    d2 = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    pred = np.array([np.bincount(ytr[i], minlength=ytr.max() + 1).argmax() for i in idx])
    return float((pred == yte).mean())

def train_ae(X, r, epochs=250, lr=0.02, seed=0):
    rng = np.random.default_rng(seed)
    n, dim = X.shape
    W1 = rng.normal(size=(dim, r)) / np.sqrt(dim); b1 = np.zeros(r)
    W2 = rng.normal(size=(r, dim)) / np.sqrt(r); b2 = np.zeros(dim)
    m = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), np.zeros_like(b2)]
    v = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), np.zeros_like(b2)]
    for t in range(1, epochs + 1):
        H = np.tanh(X @ W1 + b1); R = H @ W2 + b2
        dR = 2 * (R - X) / n
        gW2 = H.T @ dR; gb2 = dR.sum(0)
        dH = (dR @ W2.T) * (1 - H ** 2)
        gW1 = X.T @ dH; gb1 = dH.sum(0)
        for i, g in enumerate((gW1, gb1, gW2, gb2)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            st = lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if i == 0: W1 -= st
            elif i == 1: b1 -= st
            elif i == 2: W2 -= st
            else: b2 -= st
    return W1, b1

def pca_map(Xtr, Xte, r):
    mu = Xtr.mean(0)
    Z = Xtr - mu
    w, V = np.linalg.eigh(Z.T @ Z / max(1, len(Z) - 1))
    B = V[:, np.argsort(w)[::-1][:r]]
    return (Xtr - mu) @ B, (Xte - mu) @ B

rows = []
files = sorted(glob.glob(os.path.join(SETS, "*.npz")))
for path in files:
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
    X, keep = C.dedup(X)
    y = y[keep]
    n = len(X)
    ntr = n // 2
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    d0 = reading(Xtr)   # the baseline reading at the same sample size and hence the same ranks as the mapped data
    if not np.isfinite(d0) or d0 < 0.5:
        continue
    acc0 = knn(Xtr, ytr, Xte, yte)
    widths = [r for r in (4, 8, 16, 32, 64) if r < X.shape[1]]
    if not widths:
        widths = [max(2, X.shape[1] // 2)]
    for r in widths:
        A, B = pca_map(Xtr, Xte, r)
        d1 = reading(A)
        rows.append(dict(set=name, width=r, kind="principal", d0=d0, d1=d1, verdict=d1 / d0,
                         acc0=acc0, acc=knn(A, ytr, B, yte)))
        if r in widths[:2]:
            W1, b1 = train_ae(Xtr, r)
            Ch, Ct = np.tanh(Xtr @ W1 + b1), np.tanh(Xte @ W1 + b1)
            d2 = reading(Ch)
            rows.append(dict(set=name, width=r, kind="learned", d0=d0, d1=d2, verdict=d2 / d0,
                             acc0=acc0, acc=knn(Ch, ytr, Ct, yte)))
    print(f"{name:16s} n={n:5d} dim={X.shape[1]:4d} d0={d0:6.2f} acc0={acc0:.3f} "
          + " ".join(f"r{r}:{rows[i]['verdict']:.2f}/{rows[i]['acc']:.3f}" for i in range(len(rows) - len(widths) - 2, len(rows))), flush=True)

json.dump(rows, open(r"E:\code\paper011\experiments\verdict_many.json", "w"), indent=1, default=float)
print("\nsaved", len(rows), "measurements")
