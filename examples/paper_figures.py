"""Extra figures of the paper (written to results/paper_v2): study design, example movies, p values over random splits, and predicted against observed power.

Reads docs/group_comparison/tables/ and, for the two example movies, data/raw/saspt_7063294. The p values are drawn again from the
per-movie summaries with a new seed (same rules as examples/group_study.py), so the printed rates should be close to the saved ones.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy import stats

T, OUT, RAW = Path("docs/group_comparison/tables"), Path("results/paper_v2"), Path("data/raw/saspt_7063294/v1")
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8983"
H2B = "u2os_h2b-halotag_pajfx549"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": .6})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=.5)


def movies() -> pd.DataFrame:
    d = []
    for f in ("proteins", "other_laboratories"):
        m, r = pd.read_csv(T / f"{f}_movies.csv"), pd.read_csv(T / f"{f}_rates.csv")
        d.append(m[m.group.isin(r.group)].assign(set="A" if f == "proteins" else "B"))
    return pd.concat(d)


def design() -> None:
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(3.45, 2.45), dpi=400)
    ax.set(xlim=(0, 100), ylim=(0, 80)); ax.axis("off")

    def movie(x, y, c="black"):
        ax.add_patch(Rectangle((x, y), 7, 7, fc="white", ec=c, lw=.8))
        for _ in range(4):
            q = np.clip(np.cumsum(rng.normal(0, .55, (9, 2)), 0) + rng.uniform(1.8, 5.2, 2), .6, 6.4)
            ax.plot(x + q[:, 0], y + q[:, 1], color=c, lw=.5)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=.7, color="black", shrinkA=0, shrinkB=0))

    def box(x, y, w, h, t):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc="#f4f3ef", ec="black", lw=.6))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5, linespacing=1.15)

    ax.text(50, 77.5, "Movies of one experimental condition", ha="center", va="center", fontsize=8)
    for i in range(10):
        movie(5.5 + 9.1 * i, 66)
    arrow((40, 64.5), (24, 57.5)); arrow((60, 64.5), (76, 57.5))
    ax.text(50, 59, "random split", ha="center", va="center", fontsize=7.5, style="italic")
    for g, (x, c) in enumerate(((3, BLUE), (56, ORANGE))):
        for i in range(5):
            movie(x + 8.4 * i, 49, c)
        ax.text(x + 20.3, 45.6, f"Group {g + 1} ($k$ = 5 movies)", ha="center", va="center", fontsize=7.5)
    arrow((24, 42.8), (24, 38)); arrow((76, 42.8), (76, 38)); ax.plot([24, 76], [40.4, 40.4], color="black", lw=.7)
    box(2, 23, 44, 15, "Track-level test\nsample = every track")
    box(54, 23, 44, 15, "Movie-level test\nsample = one mean per movie")
    arrow((24, 23), (24, 17)); arrow((76, 23), (76, 17))
    box(2, 3, 96, 14, "Share of 2000 splits with $p$ < 0.05 = false-positive rate\n(no true difference exists; nominal rate 5%)")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "fig_design.png"); plt.close(fig)


def examples(m: pd.DataFrame) -> None:
    q = m[m.group == H2B].sort_values("mean")
    fig = plt.figure(figsize=(7.2, 2.3), dpi=400)
    ax = [fig.add_axes(b) for b in ((.003, .04, .2747, .86), (.29, .04, .2747, .86), (.655, .15, .34, .75))]
    for a, r, t in ((ax[0], q.iloc[0], "(a) H2B, lowest movie mean"), (ax[1], q.iloc[-1], "(b) H2B, highest movie mean")):
        d = pd.read_csv(RAW / Path(r.file.replace("\\", "/")).name, usecols=["trajectory", "frame", "x", "y"])
        d = d[d.trajectory >= 0].sort_values(["trajectory", "frame"])
        seg = [g[["x", "y"]].to_numpy() for _, g in d.groupby("trajectory") if (g.frame.diff() == 1).sum() >= 4]
        assert len(seg) == r.tracks, (len(seg), r.tracks)
        c = d[["x", "y"]].median().to_numpy()
        a.add_collection(LineCollection(seg, lw=.35, colors=[plt.cm.viridis(v) for v in np.random.default_rng(1).uniform(0, .85, len(seg))]))
        a.set(xlim=(c[0] - 40, c[0] + 40), ylim=(c[1] - 40, c[1] + 40), xticks=[], yticks=[], aspect="equal")
        a.plot([c[0] - 36, c[0] - 16], [c[1] - 36] * 2, color="black", lw=2)
        a.text(c[0] - 26, c[1] - 34.5, "20 pixels", ha="center", va="bottom", fontsize=7, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
        a.set_title(t, fontsize=8, loc="left", pad=3)
        print(t, r.file, r.tracks, round(r["mean"], 3))
    x0 = 0
    ticks = []
    for g, n, c in ((H2B, "H2B", BLUE), ("u2os_npm1-ht_c53_pajfx549", "NPM1", BLUE), ("u2os_halotag_pajfx549", "HaloTag", BLUE), ("DMSO", "DMSO", ORANGE), ("Halo-RPB1", "RNA pol. II", ORANGE)):
        s = m[m.group == g].sort_values("mean")
        w = (s.tracks * s["mean"]).sum() / s.tracks.sum()
        x = x0 + np.arange(len(s))
        ax[2].hlines(0, x[0] - .6, x[-1] + .6, color=GRAY, lw=.7)
        ax[2].errorbar(x, s["mean"] - w, 1.96 * np.sqrt(s.sampling_var), fmt="o", ms=2.4, lw=.7, color=c, mec="white", mew=.2)
        out = ((s["mean"] - w).abs() > 1.96 * np.sqrt(s.sampling_var)).sum()
        print(n, len(s), "movies whose 95% track interval misses the pooled mean:", out)
        ticks.append((x.mean(), f"{n}\n($M$ = {len(s)})")); x0 = x[-1] + 7
    ax[2].set_xticks(*zip(*ticks), fontsize=7)
    ax[2].set_ylabel("Movie mean minus pooled\nmean (ln units)")
    ax[2].set_title("(c) Movie means, 95% intervals from tracks", fontsize=8, loc="left", pad=3)
    clean(ax[2]); ax[2].tick_params(axis="x", length=0)
    fig.savefig(OUT / "fig_examples.png"); plt.close(fig)


def pvalues(m: pd.DataFrame) -> None:
    rng, out = np.random.default_rng(20261224), []
    for (s, g), q in m.groupby(["set", "group"]):
        n, y, v = q.tracks.to_numpy(float), q["mean"].to_numpy(), (q.sampling_var * q.tracks).to_numpy()
        k = min(5, len(q) // 2)
        o = np.array([rng.permutation(len(q))[:2 * k] for _ in range(2000)])

        def pooled(i):
            N = n[i].sum(1); M = (n[i] * y[i]).sum(1) / N
            return M, np.sqrt((((n[i] - 1) * v[i]).sum(1) + (n[i] * (y[i] - M[:, None]) ** 2).sum(1)) / (N - 1)), N
        a, b = o[:, :k], o[:, k:]
        out.append((s, stats.ttest_ind_from_stats(*pooled(a), *pooled(b), equal_var=False).pvalue, stats.ttest_ind(y[a], y[b], axis=1, equal_var=False).pvalue))
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75), dpi=400, sharey=True)
    for j, (a, t) in enumerate(zip(ax, ("(a) Every track", "(b) One mean per movie"))):
        p = np.concatenate([x[j + 1] for x in out])
        h = np.histogram(p, np.linspace(0, 1, 21))[0] / len(p) * 100
        a.bar(np.arange(20) / 20 + .025, h, .044, color=[ORANGE] + [BLUE] * 19)
        a.axhline(5, color="black", lw=.6, ls=":")
        a.text(.09, h[0] - 1, f"{h[0]:.0f}% below 0.05", fontsize=7.5, va="top") if j == 0 else a.text(.03, h[0] + 6, f"{h[0]:.0f}% below 0.05", fontsize=7.5)
        a.set(xlabel="$p$ value", xlim=(0, 1), xticks=[0, .5, 1])
        a.set_title(t, fontsize=8, loc="left", pad=3); clean(a)
        print(t, "all", (p < .05).mean().round(4), {s: round(float(np.mean([(x[j + 1] < .05).mean() for x in out if x[0] == s])), 4) for s in "AB"}, "max bin", h[1:].max().round(1))
    ax[0].set_ylabel("Share of splits (%)")
    fig.tight_layout(pad=.2, w_pad=.6)
    fig.savefig(OUT / "fig_pvalues.png"); plt.close(fig)


def planning() -> None:
    c = json.loads((T / "criteria.json").read_text())
    fig, ax = plt.subplots(figsize=(3.45, 2.1), dpi=400)
    ax.fill_between([0, 100], [-10, 90], [10, 110], color="#e9e7e0", lw=0)
    ax.plot([0, 100], [0, 100], color="black", lw=.6, ls=":")
    for s, n, col, mk in (("proteins", "Dataset A", BLUE, "o"), ("other laboratories", "Dataset B", ORANGE, "s")):
        q = pd.DataFrame(c[s]["G3"]["cells"]) * [1, 1, 100, 100]
        e = (q.predicted - q.observed)
        ax.plot(q.predicted, q.observed, mk, ms=4, color=col, mec="white", mew=.3, label=n)
        print(n, "error range", e.min().round(1), e.max().round(1), "within 10:", (e.abs() <= 10).sum(), "of", len(q))
    ax.text(14, 17.5, "within 10 points", rotation=31, fontsize=7, ha="center", color="#52514e")
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Power predicted from development data (%)", ylabel="Observed power (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=.1); clean(ax)
    fig.tight_layout(pad=.2)
    fig.savefig(OUT / "fig_planning.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m = movies()
    design(); examples(m); pvalues(m); planning()
