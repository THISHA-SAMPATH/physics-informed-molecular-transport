"""Main figure: share of false differences per condition in the confirmation run (results/group_v1)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"u2os_h2b-halotag_pajfx549": "H2B", "u2os_halotag-nls_pajfx549": "HaloTag-NLS", "u2os_halotag_pajfx549": "HaloTag", "u2os_npm1-ht_c53_pajfx549": "NPM1",
         "u2os_rara-halotag_c156_pajfx549": "RARA clone 156", "u2os_rara-halotag_c239_pajfx549": "RARA clone 239", "u2os_rara-halotag_c258_pajfx549": "RARA clone 258",
         "u2os_tfct_rara-dCTD-halotag_pajf549": "RARA dCTD", "u2os_tfct_rara-dLBD-halotag_pajf646": "RARA dLBD", "u2os_tfct_rara-dNTD-dCTD-halotag_pajf549": "RARA dNTD dCTD",
         "u2os_tfct_rara-dNTD-halotag_pajf549": "RARA dNTD", "1xNLS-Halo": "Halo-NLS", "Halo-RPB1": "RNA polymerase II", "DMSO": "Control (DMSO)", "ML": "Compound ML", "QC": "Compound QC"}
HUMAN = ("1xNLS-Halo", "Halo-RPB1", "DMSO", "ML", "QC")
TRACKS, MOVIES, INK, MUTED = "#eb6834", "#2a78d6", "#1f2328", "#59636e"


def main() -> None:
    blocks = []
    for s in ("proteins", "other_laboratories"):
        t = pd.read_csv(ROOT / f"results/group_v1/{s}_rates.csv")
        t = t[(t.k == t.groupby("group").k.transform("max")) & (t.ratio == 1)].pivot(index="group", columns="test", values="rate") * 100
        if s == "proteins":
            blocks.append(("Human cells, one laboratory", t))
        else:
            blocks += [("Human cells, two other laboratories", t.loc[list(HUMAN)]), ("Bacteria", t.drop(list(HUMAN)))]
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 8.6), dpi=200, sharex=True, gridspec_kw={"height_ratios": [len(b) + 1.2 for _, b in blocks]})
    for ax, (title, t) in zip(axes, blocks):
        t = t.sort_values("tracks Welch")
        y = range(len(t))
        ax.hlines(y, t["means Welch"], t["tracks Welch"], color="#d1d9e0", linewidth=2, zorder=1)
        ax.scatter(t["means Welch"], y, s=52, color=MOVIES, edgecolor="white", zorder=3, label="Counting cells")
        ax.scatter(t["tracks Welch"], y, s=52, color=TRACKS, marker="D", edgecolor="white", zorder=3, label="Counting tracks")
        ax.axvline(5, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.set_yticks(list(y), [NAMES.get(g, g.replace("A22_cytoskeleton_inhibitor", "A22").replace("_", " ")) for g in t.index], color=INK, fontsize=9)
        ax.set_ylim(-.7, len(t) - .3)
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlim(-2, 101)
        ax.grid(axis="x", color="#eef0f2")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        for q in ("top", "right", "left", "bottom"):
            ax.spines[q].set_visible(False)
    axes[-1].set_xlabel("Identical groups called different (% of 2,000 random splits). Dashed line: the intended 5%", color=MUTED, fontsize=9)
    fig.suptitle("Counting tracks finds differences that are not there", x=.02, y=.985, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.012, .96), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .955))
    fig.savefig(ROOT / "docs/figures/false_differences.png")


if __name__ == "__main__":
    main()
