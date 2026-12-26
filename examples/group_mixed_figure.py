"""Figure of the simulation (docs/group_comparison/tables/simulation_rates.csv). python examples/group_mixed_figure.py out.png"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
t = pd.read_csv(Path(__file__).resolve().parents[1] / "docs/group_comparison/tables/simulation_rates.csv")
e = 100 * (t["tracks Welch"] - t.expected)
for (k, cv), q in t.assign(e=e).groupby(["k", "cv"]):
    print(f"k {k} cv {cv}: track rate minus formula, mean abs {q.e.abs().mean():.1f}, largest {q.e.loc[q.e.abs().idxmax()]:.1f}; at rho 0: {100 * q['tracks Welch'][q.rho == 0].mean():.1f}")
u = t[t.cv == 1]
print("unequal, formula without the c^2 term: mean abs", (100 * (u["tracks Welch"] - 2 * norm.sf(1.959964 / np.sqrt(1 + (u.tracks - 1) * u.rho)))).abs().mean().round(1), "realised c by k", u.groupby("k").real_cv.mean().round(2).to_dict())
c = ["means Student", "means Welch", "mixed z", "mixed Satterthwaite"]
print((100 * t.groupby(["cv", "k"])[c].agg(["mean", "min", "max"])).round(1).to_string())
print((100 * t[t.rho > 0].groupby(["cv", "k"])[c + ["zero"]].mean()).round(1).to_string())
print((100 * t[t.k == 5].pivot_table(index="tracks", columns=["cv", "rho"], values="tracks Welch")).round(0).to_string())
print(t.nlargest(5, "mixed Satterthwaite").round(3).to_string())

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": .6})
fig, (l, r) = plt.subplots(1, 2, figsize=(3.45, 1.85), dpi=400)
x = np.geomspace(8, 1300, 100)
q = t[t.k == 5]
for rho in (0, .01, .05, .2):
    l.plot(x, 200 * norm.sf(1.959964 / np.sqrt(1 + (x - 1) * rho)), color="#8a8983", lw=.8, zorder=1)
    l.plot(x, 200 * norm.sf(1.959964 / np.sqrt(1 + (2 * x - 1) * rho)), color="#8a8983", lw=.8, ls=(0, (3, 2)), zorder=1)
    for cv, face in ((0, "black"), (1, "white")):
        s = q[(q.rho == rho) & (q.cv == cv)]
        l.plot(s.tracks, 100 * s["tracks Welch"], "o", ms=3.2, mfc=face, mec="black", mew=.6, zorder=2)
for rho, xx, yy in ((0, 900, 9), (.01, 900, 40), (.05, 190, 43), (.2, 26, 34)):
    l.text(xx, yy, f"{rho:g}", fontsize=7, color="#52514e", ha="center")
l.set(xscale="log", xticks=[10, 100, 1000], xticklabels=["10", "100", "1000"], ylim=(0, 100), xlabel="Tracks per movie", ylabel="False-positive rate (%)")
s = 100 * t[(t.cv == 1) & (t.rho > 0)].groupby("k")[c].mean()
for name, col, mk, lab in (("mixed z", ORANGE, "s", "Mixed, normal"), ("mixed Satterthwaite", GREEN, "^", "Mixed, Satterthwaite"), ("means Welch", BLUE, "o", "Welch, movie means")):
    r.plot(s.index, s[name], mk + "-", ms=3.4, lw=.8, color=col, mec="white", mew=.3, label=lab)
r.axhline(5, color="black", lw=.6, ls=":")
r.set(ylim=(0, 16), xlabel="Movies per group", xticks=[3, 5, 10, 20])
r.legend(frameon=False, fontsize=6.6, loc="upper right", borderpad=0, handletextpad=.3, labelspacing=.25)
for ax, n in ((l, "(a) Every track"), (r, "(b) Movie-level tests")):
    ax.set_title(n, fontsize=8, loc="left", pad=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=.5)
l.tick_params(which="minor", length=1, width=.4)
fig.tight_layout(pad=.2, w_pad=.6)
fig.savefig(sys.argv[1])
