"""The distance from the Ahlfors level, measured on the collections.

For a collection the profile is the median mass of a ball as a function of the radius.  A space on the Ahlfors level has
log mu(B(r)) linear in log r with a slope which does not change with the scale; the distance from the level is therefore
measured by the change of the local slope between a fine and a coarse scale, which is the sup over the ladder of the
deviation from a power law.

The script reports, for each collection, that change, and compares it with the spread of the five estimators, which is the
quantity the paper already reports.
"""
import glob, json, os
import numpy as np

SETS = r"E:\code\paper011\data\sets"

def std(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-12)

def dedup(X):
    _, idx = np.unique(np.round(X, 10), axis=0, return_index=True)
    return X[np.sort(idx)]

def slopes(D, fracs):
    n = D.shape[0]
    out = []
    for f in fracs:
        k = int(max(4, round(f * (n - 1))))
        if k + 1 >= D.shape[1]:
            continue
        r1, r2 = D[:, k], D[:, max(k + 1, 2 * k)]
        good = (r1 > 0) & (r2 > r1)
        if good.sum() < 20:
            continue
        out.append(float(np.median(np.log(r2[good] / r1[good]) / np.log(2.0))))
    return out

rows = []
for path in sorted(glob.glob(os.path.join(SETS, "*.npz"))):
    name = os.path.basename(path)[:-4]
    d = np.load(path)
    X = std(np.asarray(d["X"], float))
    X = dedup(X)
    if len(X) < 400:
        continue
    rng = np.random.default_rng(0)
    if len(X) > 1500:
        X = X[rng.choice(len(X), 1500, replace=False)]
    D = np.sqrt(((X[:1500, None, :] - X[None, :, :]) ** 2).sum(-1))
    D.sort(1)
    fine = slopes(D, (0.01, 0.02, 0.04))
    coarse = slopes(D, (0.10, 0.20, 0.35))
    if not fine or not coarse:
        continue
    dist = abs(float(np.median(fine)) - float(np.median(coarse)))
    rows.append(dict(name=name, dist=dist, fine=float(np.median(fine)), coarse=float(np.median(coarse))))

TAB = {r["name"]: r for r in json.load(open(r"E:\code\paper011\experiments\table_new.json"))}
for r in rows:
    key = r["name"]
    r["spread"] = TAB[key]["spread"] if key in TAB else float("nan")

print(f"{'collection':16s} {'dist':>6s} {'spread':>7s}")
for r in sorted(rows, key=lambda x: -x["dist"]):
    print(f"{r['name']:16s} {r['dist']:6.2f} {r['spread']:7.2f}")

d = np.array([r["dist"] for r in rows]); s = np.array([r["spread"] for r in rows])
ok = np.isfinite(s)
print()
print("collections:", len(rows))
print("median dist %.2f, median spread %.2f" % (np.median(d), np.median(s[ok])))
print("correlation of the two: %.3f" % np.corrcoef(d[ok], s[ok])[0, 1])
print("median of dist/spread: %.2f" % np.median((d[ok] / s[ok])))
json.dump(rows, open(r"E:\code\paper011\experiments\dist.json", "w"), indent=1)
print("saved")
