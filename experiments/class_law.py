"""The class and the choice of an estimator, computed from one distance matrix per space.

Claim (1): on the class the choice does not matter.  Many readings return the same number, and a
downstream task whose hyper-parameter is the estimated dimension returns the same accuracy whichever
reading sets it.
Claim (2): off the class the choice does matter, and the loss is what the class readouts predict.

Readings: TwoNN, the MLE of Levina and Bickerton at k = 5, 10, 20, and the correlation exponent.
Downstream task: k-nearest-neighbour classification with k = round(n^(4/(d+4))), so that the only thing
the task rewards is the accuracy of the dimension.
One pass per space: the sorted distance matrix is built once and every quantity is read from it.
"""
import sys, json
sys.path.insert(0, r"E:\code\paper011\experiments")
import numpy as np

def std(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-9)

def dedup(X):
    _, first = np.unique(np.round(X, 6), axis=0, return_index=True)
    keep = np.sort(first)
    return X[keep], keep

def sorted_dist(X, block=128):
    """sorted distances from every point to all others, self excluded."""
    n = len(X)
    D = np.empty((n, n - 1), dtype=np.float32)
    for s in range(0, n, block):
        e = min(n, s + block)
        d = np.sqrt(((X[s:e, None, :] - X[None, :, :]) ** 2).sum(-1))
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        D[s:e] = np.sort(d, axis=1)[:, :n - 1]
    return D

def readings(D):
    out = {}
    d1, d2 = D[:, 0], D[:, 1]
    ok = d1 > 0
    mu = np.sort(d2[ok] / d1[ok])
    m = len(mu)
    F = np.arange(1, m + 1) / m
    keep = (F > 0.02) & (F < 0.98)
    out["TwoNN"] = float(np.polyfit(np.log(mu[keep]), -np.log(1 - F[keep]), 1)[0])
    for k in (5, 10, 20):
        r = D[:, :k]
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(r[:, k - 1:k] / r[:, 0:k - 1])
        v = (k - 1) / lg.sum(1)
        v = v[np.isfinite(v)]
        out[f"MLE{k}"] = float(np.mean(v)) if len(v) else float("nan")
    return out

def profile(D, n, n_scales=10, max_frac=0.20, core=0.30, min_q10=8):
    """kappa across centres and Delta across scales, from the same sorted matrix."""
    nn = D[:, 0]
    thr = np.quantile(nn[nn > 0], core)
    rows = np.where(nn <= thr)[0]
    if len(rows) > 120:
        rows = rows[np.linspace(0, len(rows) - 1, 120).astype(int)]
    r_nn = float(np.median(nn[nn > 0]))
    r_sat = float(np.median(D[rows, int(max_frac * (n - 2))]))
    ratio = r_sat / max(r_nn, 1e-12)
    if not (r_sat > 1.5 * r_nn):
        return dict(ratio=float(ratio), kappa=float("nan"), Delta=float("nan"),
                    slope=float("nan"), no_band=True)
    rs = np.logspace(np.log10(r_nn), np.log10(r_sat), n_scales)
    C = np.stack([(D[rows] <= r).sum(1) for r in rs]).astype(float)
    q10 = np.quantile(C, 0.10, axis=1)
    q50 = np.median(C, axis=1)
    q90 = np.quantile(C, 0.90, axis=1)
    ok = (q10 >= min_q10) & (q50 <= max_frac * n) & (q50 > 0)
    if ok.sum() < 3:
        return None
    r, c = rs[ok], q50[ok]
    loc = np.diff(np.log(c)) / np.diff(np.log(r))
    return dict(kappa=float((q90[ok] / q10[ok]).max()),
                Delta=float(loc.max() - loc.min()),
                slope=float(np.polyfit(np.log(r), np.log(c), 1)[0]),
                ratio=float(ratio), no_band=False)

def corr_reading(D, n):
    """correlation exponent: slope of the mean count against the radius."""
    r_nn = float(np.median(D[:, 0][D[:, 0] > 0]))
    r_hi = float(np.quantile(D[:, 0][D[:, 0] > 0], 0.95))
    if not (r_hi > r_nn):
        return float("nan")
    rs = np.logspace(np.log10(r_nn), np.log10(r_hi), 8)
    C = np.mean([(D[sample] <= r).sum(1) for r in rs for sample in [np.arange(n)[::7]]], axis=0) if False else None
    rows = np.arange(n)[::7]
    C = np.stack([(D[rows] <= r).sum(1) for r in rs]).astype(float)
    c = np.median(C, axis=1)
    ok = c > 0
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(rs[ok]), np.log(c[ok]), 1)[0])

def knn_accuracy(Xtr, ytr, Xte, yte, k):
    k = int(max(1, min(k, len(Xtr))))
    d2 = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    pred = np.array([np.bincount(ytr[i], minlength=ytr.max() + 1).argmax() for i in idx])
    return float((pred == yte).mean())

def analyse(name, X, y, known=None, cap=1500, seed=0):
    X = np.asarray(X, dtype=np.float32)
    if len(X) > cap:
        s = np.random.default_rng(seed).choice(len(X), cap, replace=False)
        X, y = X[s], y[s]
    X, keep = dedup(X)
    y = y[keep]
    n = len(X)
    D = sorted_dist(X)
    rd = readings(D)
    rd["correlation"] = corr_reading(D, n)
    for k in list(rd):
        if not np.isfinite(rd[k]) or not (0.3 <= rd[k] <= 60.0):
            rd[k] = float("nan")
    p = profile(D, n)
    v = np.array([t for t in rd.values() if np.isfinite(t)])
    if p is None:
        return None
    ntr = n // 2
    acc = {}
    for key, d in rd.items():
        if not np.isfinite(d):
            continue
        kk = int(round(ntr ** (4.0 / (max(d, 0.2) + 4.0))))
        acc[key] = knn_accuracy(X[:ntr], y[:ntr], X[ntr:], y[ntr:], max(3, kk))
    a = np.array(list(acc.values()))
    return dict(name=name, known=known, n=int(n), dim=int(X.shape[1]),
                readings={k: (float(vv) if np.isfinite(vv) else None) for k, vv in rd.items()},
                spread=float((v.max() - v.min()) / max(1e-9, np.median(v))),
                kappa=p["kappa"], Delta=p["Delta"], slope=p["slope"],
                ratio=p["ratio"], no_band=p.get("no_band", False), n_readings=int(len(v)),
                acc=acc, acc_max=float(a.max()), acc_min=float(a.min()),
                acc_loss=float(1 - a.min() / a.max()))

def synth(d, n=1500, classes=8, ambient=30, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(ambient, d)))
    centres = rng.normal(size=(classes, d)) * 3.0
    y = rng.integers(0, classes, n)
    Z = centres[y] + rng.normal(size=(n, d))
    return std(Z @ Q.T), y

def read_idx(path):
    import gzip, struct
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        nd = magic & 0xFF
        dims = struct.unpack(">" + "I" * nd, f.read(4 * nd))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)

def idx_class(img, lbl, cap=1500, seed=0):
    X = read_idx(img).astype(np.float32).reshape(len(read_idx(img)), -1) / 255.0
    y = read_idx(lbl).astype(int)
    rng = np.random.default_rng(seed)
    s = rng.choice(len(X), min(cap, len(X)), replace=False)
    return std(X[s]), y[s]

def har(fx, fy, cap=1500, seed=0):
    X = np.loadtxt(fx, dtype=np.float32)
    y = np.loadtxt(fy, dtype=int) - 1
    rng = np.random.default_rng(seed)
    if len(X) > cap:
        s = rng.choice(len(X), cap, replace=False)
        X, y = X[s], y[s]
    return std(X), y

def arff(path):
    X, y, d = [], [], False
    for line in open(path, encoding="utf-8", errors="ignore"):
        t = line.strip()
        if not d:
            if t.lower().startswith("@data"):
                d = True
            continue
        if not t or t.startswith("%"):
            continue
        p = [v.strip().strip("'") for v in t.split(",")]
        try:
            X.append([float(v) for v in p[:-1]])
            y.append(p[-1])
        except ValueError:
            pass
    ys = {c: i for i, c in enumerate(sorted(set(y)))}
    return std(np.asarray(X, dtype=np.float32)), np.array([ys[c] for c in y])

def from_table(path, cap=1500, seed=0, skip_header=False):
    A = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2, encoding="utf-8-sig",
                   comments=None, skiprows=1 if skip_header else 0)
    X, y = A[:, :-1], A[:, -1].astype(int)
    rng = np.random.default_rng(seed)
    if len(X) > cap:
        s = rng.choice(len(X), cap, replace=False)
        X, y = X[s], y[s]
    return std(X), y

def letters(path, cap=1500, seed=0):
    L = np.loadtxt(path, delimiter=",", dtype=str, ndmin=2)
    X = L[:, 1:].astype(np.float32)
    codes = {c: i for i, c in enumerate(np.unique(L[:, 0]))}
    y = np.array([codes[c] for c in L[:, 0]])
    rng = np.random.default_rng(seed)
    if len(X) > cap:
        s = rng.choice(len(X), cap, replace=False)
        X, y = X[s], y[s]
    return std(X), y

rows = []
for d in (2, 4, 6, 8):
    X, y = synth(d)
    r = analyse(f"clusters on a {d}-dimensional subspace", X, y, known=d)
    if r:
        rows.append(r)

loaders = [
    ("letters", lambda: letters(r"E:\code\paper011\data\letter\letter-recognition.data")),
    ("pen digits", lambda: from_table(r"E:\code\paper011\data\pid\pendigits.tra")),
    ("Isolet", lambda: from_table(r"E:\code\paper011\data\isolet\isolet1234.txt")),
    ("bean", lambda: arff(r"E:\code\paper011\data\bean\DryBeanDataset\Dry_Bean_Dataset.arff")),
    ("MNIST", lambda: idx_class(r"E:\code\paper011\data\test-images.gz",
                               r"E:\code\paper011\data\test-labels.gz")),
    ("Fashion", lambda: idx_class(r"E:\code\paper011\data\fashion-test-img",
                                 r"E:\code\paper011\data\fashion-test-lbl")),
    ("KMNIST", lambda: idx_class(r"E:\code\paper011\data\kmnist-test-img",
                                r"E:\code\paper011\data\kmnist-test-lbl")),
    ("HAR", lambda: har(r"E:\code\paper011\data\har\UCI HAR Dataset\test\X_test.txt",
                        r"E:\code\paper011\data\har\UCI HAR Dataset\test\y_test.txt")),
]
for name, fn in loaders:
    try:
        out = fn()
        if out is None:
            continue
        X, y = out
        r = analyse(name, X, y)
        if r:
            rows.append(r)
        else:
            print(f"skip {name}")
    except Exception as ex:
        print(f"fail {name}: {type(ex).__name__} {ex}")

print(f"{'data':42s} {'known':>5s} {'kap':>6s} {'Delta':>5s} {'ratio':>5s} {'sprd':>5s} {'accmax':>6s} {'accloss':>7s}")
for r in rows:
    print(f"{r['name']:42s} {str(r['known']):>5s} {r['kappa']:6.2f} {r['Delta']:5.2f} "
          f"{r['ratio']:5.2f} {r['spread']:5.3f} {r['acc_max']:6.3f} {r['acc_loss']:7.3f}")
json.dump(rows, open(r"E:\code\paper011\experiments\class_law.json", "w"), indent=1)
print("saved")
