"""Figure 1: the profiles and the tolerance against the sample.

Panel (a): the log-profile of the four spaces on the fixed mass window.
Panel (b): the certified tolerance against the sample size, log-log, with the
           standard deviation over five seeds and the reference slope N^{-1/2}.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C = {"torus": "#1f5fa8", "sphere": "#c4472a", "logweight": "#2f7d4f", "sqdiag": "#8a5aa8"}
LAB = {"torus": "flat torus", "sphere": "sphere $S^2$",
       "logweight": "log weight", "sqdiag": "square + diagonal"}

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "dde_final.json")))
S = res["synthetic"]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))

# ---- panel (a): the profiles, recomputed on the fixed mass window
def sample(name, N, rng):
    if name == "torus":
        return rng.uniform(0, 1, size=(N, 2))
    if name == "sphere":
        v = rng.normal(size=(N, 3))
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    if name == "logweight":
        u = rng.uniform(0, 1, size=N)
        g = np.linspace(1e-7, 1, 8000)
        cdf = g * (2 + np.log(1 / g)) / 2
        cdf /= cdf[-1]
        return np.interp(u, cdf, g)
    k = rng.random(N) < 0.5
    P = rng.uniform(0, 1, size=(N, 2))
    t = rng.uniform(0, 1, size=N)
    P[k, 0] = t[k]
    P[k, 1] = t[k]
    return P


def dist(name, P, x):
    if name == "torus":
        d = np.abs(P - x)
        d = np.minimum(d, 1 - d)
        return np.sqrt((d ** 2).sum(1))
    if name == "sphere":
        return np.arccos(np.clip(P @ (x / np.linalg.norm(x)), -1, 1))
    if name == "logweight":
        return np.abs(P - x)
    return np.sqrt(((P - x) ** 2).sum(1))


def prof(name, P, x, N):
    d = np.sort(dist(name, P, x))
    lo, hi = d[min(int(0.0677 * N), N - 1)], d[min(int(0.5 * N), N - 1)]
    r = np.geomspace(lo, hi, 40)
    cnt = np.array([(d <= q).sum() for q in r])
    ok = cnt >= 10
    return np.log(r[ok]), np.log(cnt[ok] / N)


for nm in ("torus", "sphere", "logweight", "sqdiag"):
    rng = np.random.default_rng(200)
    P = sample(nm, 16000, rng)
    x = {"torus": np.zeros(2), "sphere": np.array([0.0, 0.0, 1.0]),
         "logweight": 0.0, "sqdiag": np.array([0.5, 0.5])}[nm]
    lg, lm = prof(nm, P, x, 16000)
    ax[0].plot(lg - lg[0], lm - lm[0], color=C[nm], label=LAB[nm])
ax[0].set_xlabel(r"$\log(r/r_0)$")
ax[0].set_ylabel(r"$\log(m(r)/m(r_0))$")
ax[0].set_title("(a) profiles")
ax[0].legend(loc="upper left", handlelength=1.4)
ax[0].grid(alpha=0.25, lw=0.4)

# ---- panel (b): tau against N with the error bars and the reference slope
NS = sorted(int(k) for k in S["torus"].keys())
for nm in ("torus", "sphere", "logweight", "sqdiag"):
    tau = [S[nm][str(N)]["tau"] for N in NS]
    std = [S[nm][str(N)]["tau_std"] for N in NS]
    ax[1].errorbar(NS, tau, yerr=std, marker="o", color=C[nm], label=LAB[nm],
                   capsize=2, elinewidth=0.6)
ref = [S["torus"][str(NS[0])]["tau"] * np.sqrt(NS[0] / n) for n in NS]
ax[1].plot(NS, ref, ls=":", color="0.4", lw=0.9)
ax[1].annotate(r"$N^{-1/2}$", xy=(NS[-2], ref[-2]), xytext=(4, -12),
               textcoords="offset points", fontsize=7.5, color="0.3")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"sample size $N$")
ax[1].set_ylabel(r"certified tolerance $\tau$")
ax[1].set_title("(b) tolerance against the sample")
ax[1].grid(alpha=0.25, lw=0.4, which="both")
ax[1].legend(loc="lower left", handlelength=1.4)

for a in ax:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)

fig.tight_layout(pad=0.3)
out = os.path.join(HERE, "fig1.pdf")
fig.savefig(out)
print("wrote", out)

