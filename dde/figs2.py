"""Figure 2: the reported interval of local readings, per data set.

Each row is one benchmark set. The bar spans the readings of the fine and the coarse
third of the certified window, and the dot is the reading the algorithm reports. The
width of the bar is the scale dependence of the reading; the certified tolerance is
printed in the label.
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
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

E = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(E, "real_large.json")))
bench = {r["name"]: r for r in json.load(open(os.path.join(E, "..", "experiments", "table_new.json")))}
sel = [r for r in rows if r["name"] in bench and "interval" in r]
sel.sort(key=lambda r: r["interval"][1] - r["interval"][0])

names = [r["name"].replace("_", " ") for r in sel]
lo = np.array([min(r["interval"]) for r in sel])
hi = np.array([max(r["interval"]) for r in sel])
mid = np.array([r["reading"] for r in sel])
tau = np.array([r["adaptive"] for r in sel])

y = np.arange(len(sel))
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.hlines(y, lo, hi, color="#9aa7b4", lw=1.6, zorder=1)
ax.scatter(lo, y, s=14, color="#1f5fa8", zorder=2, label="fine third")
ax.scatter(hi, y, s=14, color="#c4472a", zorder=2, label="coarse third")
ax.scatter(mid, y, s=22, color="black", marker="|", zorder=3, label="reported reading")
ax.set_yticks(y)
ax.set_yticklabels([f"{n}  ({t:.2f})" for n, t in zip(names, tau)])
ax.set_xlabel("reading")
ax.set_title("interval of local readings, per data set (tolerance in brackets)")
ax.grid(axis="x", alpha=0.25, lw=0.4)
ax.legend(loc="lower right", handlelength=1.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout(pad=0.3)
out = os.path.join(E, "fig2.pdf")
fig.savefig(out)
print("wrote", out, " rows:", len(sel))
