"""The certificate as an unsupervised early warning, on a modern learned representation.

A two layer network is trained on CIFAR-10 and its hidden layer is taken as the representation.  The representation is
then compressed in two ways which are standard in practice: nested truncation of the coordinates, which is the
structure Matryoshka representations use, and pruning of the smallest weights of the first layer.  For each level of
compression the verdict of the paper is computed, the reading of the compressed representation divided by that of the
uncompressed one, together with the accuracy of a nearest centroid probe and the recall at ten.

The question is whether the verdict, which uses no label, warns before the probe accuracy falls.
"""
import os, sys, json
sys.path.insert(0, r"E:\code\paper011\experiments")
import numpy as np
import class_law as C

CIF = r"E:\code\paper011\data\cifar-10-batches-bin"

def load_cifar(n_per=1000, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for b in range(1, 6):
        path = os.path.join(CIF, f"data_batch_{b}.bin")
        A = np.fromfile(path, dtype=np.uint8).reshape(-1, 3073)
        for c in range(10):
            idx = np.where(A[:, 0] == c)[0]
            take = rng.choice(idx, min(n_per // 5, len(idx)), replace=False)
            Xs.append(A[take, 1:].astype(np.float32) / 255.0)
            ys.append(np.full(len(take), c))
    return np.vstack(Xs), np.concatenate(ys)

def pca(X, r):
    mu = X.mean(0)
    w, V = np.linalg.eigh((X - mu).T @ (X - mu) / max(1, len(X) - 1))
    return mu, V[:, np.argsort(w)[::-1][:r]]

def train_mlp(X, y, hidden=256, epochs=120, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n, dim = X.shape
    W1 = rng.normal(size=(dim, hidden)) / np.sqrt(dim); b1 = np.zeros(hidden)
    W2 = rng.normal(size=(hidden, 10)) / np.sqrt(hidden); b2 = np.zeros(10)
    Y = np.eye(10)[y]
    for _ in range(epochs):
        H = np.tanh(X @ W1 + b1)
        Z = H @ W2 + b2
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        dZ = (P - Y) / n
        gW2 = H.T @ dZ; gb2 = dZ.sum(0)
        dH = (dZ @ W2.T) * (1 - H ** 2)
        gW1 = X.T @ dH; gb1 = dH.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return W1, b1, W2, b2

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

def centroid_probe(Etr, ytr, Ete, yte):
    Cc = np.stack([Etr[ytr == c].mean(0) for c in range(10)])
    d2 = ((Ete[:, None, :] - Cc[None, :, :]) ** 2).sum(-1)
    return float((d2.argmin(1) == yte).mean())

def recall_at(Etr, ytr, Ete, yte, k=10, block=200):
    hits = []
    for s in range(0, len(Ete), block):
        e = min(len(Ete), s + block)
        d2 = ((Ete[s:e, None, :] - Etr[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        hits.append((ytr[idx] == yte[s:e, None]).any(1))
    return float(np.concatenate(hits).mean())

X, y = load_cifar()
print("cifar:", X.shape, flush=True)
ntr = len(X) // 2
mu, B = pca(X[:ntr], 128)          # fit on the training half only
Xp = (X - mu) @ B
Xtr, ytr, Xte, yte = Xp[:ntr], ytr if False else y[:ntr], Xp[ntr:], y[ntr:]
W1, b1, W2, b2 = train_mlp(Xtr, ytr, seed=0)
Etr, Ete = np.tanh(Xtr @ W1 + b1), np.tanh(Xte @ W1 + b1)
print("training accuracy", float(((Etr @ W2 + b2).argmax(1) == ytr).mean()), flush=True)

base_read = reading(Etr)
base_probe = centroid_probe(Etr, ytr, Ete, yte)
base_rec = recall_at(Etr, ytr, Ete, yte)
print(f"uncompressed: reading {base_read:.2f} probe {base_probe:.3f} recall@10 {base_rec:.3f}", flush=True)

rows = []
# nested truncation, coordinates ordered by variance of the hidden activations
order = np.argsort(Etr.var(0))[::-1]
for r in (8, 16, 32, 64, 128, 256):
    A, Bq = Etr[:, order[:r]], Ete[:, order[:r]]
    rows.append(dict(kind="truncation", level=r, verdict=reading(A) / base_read,
                     probe=centroid_probe(A, ytr, Bq, yte), recall=recall_at(A, ytr, Bq, yte)))

# pruning of the smallest weights of the first layer, the representation recomputed
flat = np.abs(W1).ravel()
for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
    thr = np.quantile(flat, q)
    W1p = W1.copy(); W1p[np.abs(W1p) <= thr] = 0.0
    A, Bq = np.tanh(Xtr @ W1p + b1), np.tanh(Xte @ W1p + b1)
    rows.append(dict(kind="pruning", level=q, verdict=reading(A) / base_read,
                     probe=centroid_probe(A, ytr, Bq, yte), recall=recall_at(A, ytr, Bq, yte)))

print(f"\n{'kind':10s} {'level':>6s} {'verdict':>8s} {'probe':>6s} {'recall':>7s}")
for r in rows:
    print(f"{r['kind']:10s} {r['level']:6.2f} {r['verdict']:8.2f} {r['probe']:6.3f} {r['recall']:7.3f}", flush=True)
json.dump(dict(base=dict(reading=base_read, probe=base_probe, recall=base_rec), rows=rows),
          open(r"E:\code\paper011\experiments\modern.json", "w"), indent=1, default=float)
print("saved")
