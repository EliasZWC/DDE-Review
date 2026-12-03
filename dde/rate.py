"""The rate of the certificate with the window chosen as a function of N.

For each N the window has the length L = 2/s of the theorem and its coarse end is
scanned over the available masses; the window with the smallest tolerance is taken.
The measured exponent of tau(N) is fitted and compared with the prediction
alpha / (2 alpha + s) for the second-order exponent alpha of each space.
"""
import json
import os

import numpy as np
from scipy.stats import norm

DELTA = 0.1
A = 1.0
SEEDS = 4
NS = (4000, 16000, 64000, 256000)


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


# the second-order exponent of each space, used only for the window length
ALPHA = {"torus": np.inf, "sphere": 2.0, "logweight": 1.0, "sqdiag": 1.0}
S = {"torus": 2.0, "sphere": 2.0, "logweight": 1.0, "sqdiag": 1.5}


def tau_best(d, N, Lwant):
    ds = np.sort(d)
    radii = np.geomspace(ds[max(1, int(1.5 / N * N) // 1)] * 1.0, ds[min(int(0.6 * N), N - 1)], 140)
    if radii[0] <= 0:
        return None
    cnt = np.array([(ds <= r).sum() for r in radii])
    m = cnt / float(N)
    ok = (cnt >= 10) & (m < 1.0)
    r, m = radii[ok], m[ok]
    if len(r) < 12:
        return None
    u, y = np.log(r), np.log(m)
    zq = float(norm.ppf(1.0 - DELTA / (2.0 * len(r))))
    eta = np.maximum(zq * np.sqrt((1.0 - m) / (N * m)), 1e-12)
    best = None
    for i in range(len(u)):
        j = int(np.searchsorted(u, u[i] + Lwant))
        if j >= len(u) or abs((u[j] - u[i]) - Lwant) > 0.4:
            continue
        uw, yw, ew = u[i:j + 1], y[i:j + 1], eta[i:j + 1]
        w = 1.0 / ew ** 2
        M = np.vstack([uw, np.ones_like(uw)]).T
        W = np.diag(w)
        c = np.linalg.solve(M.T @ W @ M, M.T @ W @ yw)
        dhat = float(np.max(np.abs(yw - M @ c)))
        tau = 2.0 * A * (dhat + 2.0 * float(np.max(ew)))
        if best is None or tau < best[1]:
            best = (float(c[0]), tau)
    return best


def main():
    out = {}
    for name in ("torus", "sphere", "logweight", "sqdiag"):
        L = 2.0 / S[name]
        out[name] = {}
        for N in NS:
            taus, ss = [], []
            for sd in range(SEEDS):
                rng = np.random.default_rng(300 + sd)
                P = {"torus": s_torus, "sphere": s_sphere,
                     "logweight": s_logweight, "sqdiag": s_sqdiag}[name](N, rng)
                b = tau_best(dist(name, P, centre(name, P)), N, L)
                if b:
                    ss.append(b[0]); taus.append(b[1])
            if taus:
                out[name][N] = dict(tau=float(np.mean(taus)), tau_std=float(np.std(taus)),
                                    s=float(np.mean(ss)), n=len(taus))
                print(f"{name:10s} N={N:6d} L={L:.2f} tau={np.mean(taus):.4f}"
                      f"±{np.std(taus):.4f} s={np.mean(ss):.3f}", flush=True)

    # the fitted exponent of tau(N) against N
    print("\nfitted exponents of tau(N):")
    for name in out:
        keys = sorted(out[name])
        xs = np.log(np.array(keys, dtype=float))
        ys = np.log(np.array([out[name][k]["tau"] for k in keys]))
        slope = float(np.polyfit(xs, ys, 1)[0])
        al = ALPHA[name]
        pred = -0.5 if not np.isfinite(al) else -al / (2 * al + S[name])
        print(f"  {name:10s} measured {slope:+.3f}   predicted {pred:+.3f}")

    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "dde_rate.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
