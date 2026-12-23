"""Picture for orientation: real H2B protein tracks (Spot-On, doi:10.5281/zenodo.834781, CC BY 4.0) beside simulated tracks of the three
motion types. Not an analysis; nothing is estimated here.

    .\\.venv\\Scripts\\python.exe examples\\plot_protein_tracks.py --out results\\visuals_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.spoton import list_files, load_cell  # noqa: E402

ZIP = REPO_ROOT / "data/raw/spoton_834781/v1/CSV_U2OS_H2B_ExpA_PAJF549.zip"
BLUE, INK, MUTED = "#2a78d6", "#0b0b0b", "#52514e"
DT, D = 0.05, 0.2  # s, um^2/s


def simulated(rng, n=60):
    step = np.sqrt(2 * D * DT)
    z = rng.normal(0, step, (n, 2))
    brown = np.cumsum(z, 0)
    direct = np.cumsum(rng.normal(0, step, (n, 2)) + np.array([1.6, 0.9]) * DT, 0)
    k, conf = 6.0, np.zeros((n, 2))
    a = np.exp(-k * DT)
    for i in range(1, n):
        conf[i] = a * conf[i - 1] + rng.normal(0, np.sqrt(D / k * (1 - a * a)), 2)
    return {"Brownian: wanders freely": brown, "Directed: carried one way": direct, "Confined: trapped in a small area": conf}


def bar(ax, length, label):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + 0.06 * (x1 - x0), y0 + 0.07 * (y1 - y0)
    ax.plot([x, x + length], [y, y], color=INK, lw=3, solid_capstyle="butt")
    ax.text(x, y + 0.02 * (y1 - y0), label, color=INK, fontsize=9, va="bottom")


def clean(ax, title):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d5d4cf")


def square(ax, xy, half=None):
    c = (xy.min(0) + xy.max(0)) / 2
    h = half or 0.6 * np.ptp(xy, axis=0).max()
    ax.set_xlim(c[0] - h, c[0] + h), ax.set_ylim(c[1] - h, c[1] + h)
    ax.set_aspect("equal")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    info = list_files(ZIP)[0]
    df, _, _ = load_cell(ZIP, info)
    xy = df[["x", "y"]].to_numpy()
    n = df.groupby("track_id").size()
    best = n[n >= 12].index
    out.mkdir(parents=True)
    print(info.name, len(df), "positions", len(n), "tracks", len(best), "with 12+ points")

    sims = simulated(np.random.default_rng(4))
    fig, axs = plt.subplots(2, 3, figsize=(13, 9), facecolor="white")
    ax = axs[0, 0]
    ax.scatter(xy[:, 0], xy[:, 1], s=1.2, c=BLUE, alpha=0.35, linewidths=0)
    square(ax, xy), clean(ax, "REAL: every H2B position in one recording"), bar(ax, 5, "5 µm")
    # zoom on the 2.5 um window with the most long tracks
    cent = df[df.track_id.isin(best)].groupby("track_id")[["x", "y"]].mean().to_numpy()
    c = cent[np.argmax([(np.abs(cent - p).max(1) < 1.25).sum() for p in cent])]
    ax.add_patch(plt.Rectangle(c - 1.25, 2.5, 2.5, fill=False, ec=INK, lw=1.5))
    ax = axs[0, 1]
    ax.add_collection(LineCollection([g[["x", "y"]].to_numpy() for _, g in df[df.track_id.isin(best)].groupby("track_id")], colors=BLUE, lw=1.2))
    ax.set_xlim(c[0] - 1.25, c[0] + 1.25), ax.set_ylim(c[1] - 1.25, c[1] + 1.25), ax.set_aspect("equal")
    clean(ax, "REAL: zoom into the black box, longer tracks"), bar(ax, 0.5, "0.5 µm")
    ax = axs[0, 2]
    one = df[df.track_id == n.idxmax()][["x", "y"]].to_numpy()
    ax.plot(*one.T, "-o", color=BLUE, lw=1.5, ms=4), square(ax, one)
    clean(ax, f"REAL: one H2B molecule ({len(one)} positions)"), bar(ax, 0.05, "0.05 µm")
    for ax, (name, p) in zip(axs[1], sims.items()):
        ax.plot(*p.T, "-o", color=BLUE, lw=1.5, ms=3.5), square(ax, p, 3.5 if "Directed" in name else 1.3)
        clean(ax, "SIMULATED  " + name), bar(ax, 0.5, "0.5 µm")
    fig.text(0.01, 0.01, "Real data: Spot-On, U2OS H2B, doi:10.5281/zenodo.834781 (CC BY 4.0). Simulated: D = 0.2 µm²/s, 50 ms per frame. Panels have different scales.",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5)
    fig.savefig(out / "protein_tracks.png", dpi=130)

    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4), facecolor="white")
    art = []
    for ax, (name, p) in zip(axs, sims.items()):
        square(ax, p, 3.5 if "Directed" in name else 1.3), clean(ax, name), bar(ax, 0.5, "0.5 µm")
        art.append((ax.plot([], [], color=BLUE, lw=1.3, alpha=0.6)[0], ax.plot([], [], "o", color=BLUE, ms=11)[0], p))
    fig.text(0.01, 0.02, "Simulated molecules, 50 ms per frame, shown at half speed", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def draw(i):
        for line, dot, p in art:
            line.set_data(*p[: i + 1].T), dot.set_data(*p[i: i + 1].T)
        return [a for t in art for a in t[:2]]
    FuncAnimation(fig, draw, frames=60).save(out / "motion_types.gif", writer=PillowWriter(fps=10), dpi=80)
    print("saved in", out)


if __name__ == "__main__":
    main()
