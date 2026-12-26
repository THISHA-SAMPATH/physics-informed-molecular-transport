"""Why counting tracks misleads: the design effect of each condition against its measured false-difference rate.

Exploratory, written after the confirmation run; uses only docs/group_comparison/tables/. Writes results/paper_v2/design_effect.csv and two figures.

n_i tracks and mean m_i in movie i, pooled mean m, average number of tracks n, variance of all tracks s2:
    D = n * sum(n_i^2 (m_i - m)^2) / ((M - 1) n^2) / s2        (equal n_i: 1 + (n - 1) * rho, rho = intraclass correlation)
    expected rate of p < 0.05 for a z test that takes tracks as independent = 2 * Phi(-1.96 / sqrt(D))
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

T, OUT = Path("docs/group_comparison/tables"), Path("results/paper_v2")
NAMES = {"u2os_h2b-halotag_pajfx549": "H2B", "u2os_halotag-nls_pajfx549": "HaloTag-NLS", "u2os_halotag_pajfx549": "HaloTag", "u2os_npm1-ht_c53_pajfx549": "NPM1",
         "u2os_rara-halotag_c156_pajfx549": "RARA clone 156", "u2os_rara-halotag_c239_pajfx549": "RARA clone 239", "u2os_rara-halotag_c258_pajfx549": "RARA clone 258",
         "u2os_tfct_rara-dCTD-halotag_pajf549": "RARA dCTD", "u2os_tfct_rara-dLBD-halotag_pajf646": "RARA dLBD", "u2os_tfct_rara-dNTD-dCTD-halotag_pajf549": "RARA dNTD dCTD",
         "u2os_tfct_rara-dNTD-halotag_pajf549": "RARA dNTD", "1xNLS-Halo": "Halo-NLS", "Halo-RPB1": "RNA polymerase II", "DMSO": "DMSO control", "ML": "Compound ML", "QC": "Compound QC",
         "Tsr-24xMS2 A22_cytoskeleton_inhibitor": "Tsr, A22", "Tsr-24xMS2_Rifampicin": "Tsr, rifampicin", "Tsr-24xMS2_no_cardiolipin": "Tsr, no cardiolipin"}
SETS = {"Dataset A, human cells": ("#2a78d6", "o"), "Dataset B, human cells": ("#eb6834", "s"), "Dataset B, bacteria": ("#1baf7a", "^")}


def rate(d):
    return 2 * norm.sf(norm.ppf(.975) / np.sqrt(d))


def table() -> pd.DataFrame:
    rows = []
    for f in ("proteins", "other_laboratories"):
        m, r = pd.read_csv(T / f"{f}_movies.csv"), pd.read_csv(T / f"{f}_rates.csv")
        r = r[(r.ratio == 1) & (r.k == r.groupby("group").k.transform("max"))].pivot(index=["group", "k"], columns="test", values="rate").reset_index()
        for x in r.to_dict("records"):
            q = m[m.group == x["group"]]
            n, y, M = q.tracks.to_numpy(float), q["mean"].to_numpy(), len(q)
            s2_in = q.sampling_var.to_numpy() * n
            mean = (n * y).sum() / n.sum()
            s2 = (((n - 1) * s2_in).sum() + (n * (y - mean) ** 2).sum()) / (n.sum() - 1)
            d = (n * (y - mean)) @ (n * (y - mean)) / (M - 1) / n.mean() / s2
            part = "Dataset A, human cells" if f == "proteins" else "Dataset B, human cells" if x["group"] in ("1xNLS-Halo", "Halo-RPB1", "DMSO", "ML", "QC") else "Dataset B, bacteria"
            rows.append({"set": part, "condition": NAMES.get(x["group"], x["group"].replace("-24xMS2", "").replace("attHK022 Tsr", "Tsr, attHK022").replace("Tsr_del", "Tsr, del")), "movies": M, "tracks": int(n.sum()),
                         "mean_tracks": n.mean(), "k": x["k"], "design_effect": d, "rho": (d - 1) / (n.mean() - 1), "expected": rate(d), "tracks_welch": x["tracks Welch"], "movies_welch": x["means Welch"]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = table()
    a.round(5).to_csv(OUT / "design_effect.csv", index=False, lineterminator="\n")
    e = (a.expected - a.tracks_welch).abs()
    print(a.round(3).to_string())
    print("r", a.expected.corr(a.tracks_welch), "mean abs error", e.mean(), "median", e.median(), "largest", e.max(), a.condition[e.idxmax()], "within 0.05:", (e <= .05).sum())
    print(a.groupby("set")[["movies", "tracks"]].sum(), a.groupby("set")[["design_effect", "rho", "mean_tracks", "tracks_welch"]].agg(["min", "median", "max"]).round(4).T)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": .6})

    fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.65), dpi=400, sharex=True, height_ratios=[11, 5, 10])
    for ax, (s, (c, mk)) in zip(axes, SETS.items()):
        q = a[a.set == s].sort_values("tracks_welch")
        i = np.arange(len(q))
        ax.hlines(i, 100 * q.movies_welch, 100 * q.tracks_welch, color="#c9c8c2", lw=.8)
        ax.plot(100 * q.movies_welch, i, "o", ms=3.4, mfc="white", mec="black", mew=.8, label="One mean per movie")
        ax.plot(100 * q.tracks_welch, i, "o", ms=3.6, color="black", label="Every track")
        ax.axvline(5, color="black", lw=.6, ls=":")
        ax.set_yticks(i, q.condition, fontsize=7)
        ax.set_ylim(-.7, len(q) - .3)
        ax.set_title(s, fontsize=8, loc="left", pad=2, style="italic")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=.5)
    axes[-1].set_xlabel("False-positive rate (% of 2000 splits)")
    axes[-1].set_xlim(0, 100)
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=2, loc="upper center", handletextpad=.1, borderpad=0)
    fig.tight_layout(h_pad=.4, pad=.2, rect=(0, 0, 1, .965))
    fig.savefig(OUT / "fig_rates.png")

    fig, (l, r) = plt.subplots(1, 2, figsize=(3.45, 1.95), dpi=400)
    l.plot([0, 100], [0, 100], color="black", lw=.6, ls=":")
    x = np.geomspace(5, 20000, 200)
    for rho in (.001, .01, .1):
        r.plot(x, 100 * rate(1 + (x - 1) * rho), color="#8a8983", lw=.8)
        j = {.001: 9000, .01: 700, .1: 60}[rho]
        r.text(j, 100 * rate(1 + (j - 1) * rho) + {.001: -13, .01: -13, .1: 9}[rho], f"{rho:g}", fontsize=7, ha="left" if rho < .1 else "right", color="#52514e")
    for s, (c, mk) in SETS.items():
        q = a[a.set == s]
        l.plot(100 * q.expected, 100 * q.tracks_welch, mk, ms=3.4, color=c, mec="white", mew=.3, label=s)
        r.plot(q.mean_tracks, 100 * q.tracks_welch, mk, ms=3.4, color=c, mec="white", mew=.3)
    l.set(xlim=(0, 100), ylim=(0, 100), xlabel="Expected from (4) (%)", ylabel="Measured (%)")
    r.set(xscale="log", ylim=(0, 100), xlabel="Tracks per movie")
    for ax, t in ((l, "(a)"), (r, "(b)")):
        ax.set_title(t, fontsize=8, loc="left", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, width=.5)
    fig.legend(*l.get_legend_handles_labels(), frameon=False, fontsize=6.6, ncol=3, loc="upper center", handletextpad=0, columnspacing=.6, borderpad=0)
    fig.tight_layout(pad=.2, rect=(0, 0, 1, .92))
    fig.savefig(OUT / "fig_design_effect.png")


if __name__ == "__main__":
    main()
