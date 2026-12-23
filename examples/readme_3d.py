"""Rotating 3D view of real tracks for the README: free HaloTag and the DNA packing protein H2B, one cell each (Zenodo 7063294, CC0).

Height is time, floor is the position in the cell. Tracks are the longest ones of a fixed square, not chosen by how they look.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/saspt_7063294/v1"
CELLS = (("Free protein (HaloTag)", "u2os_halotag_rep1_pajfx549_region_0_7ms_trajs.csv", "#eb6834"), ("Held by DNA (H2B)", "u2os_h2b-halotag_rep1_pajfx549_region_0_7ms_trajs.csv", "#2a78d6"))
SIDE, POINTS, TRACKS, STEP_MS = 60, 12, 45, 7.48  # square side in camera pixels
INK, MUTED = "#1f2328", "#59636e"


def tracks(name: str) -> list[np.ndarray]:
    d = pd.read_csv(RAW / name, usecols=["trajectory", "frame", "x", "y"])
    d = d[d.trajectory >= 0].sort_values(["trajectory", "frame"])
    cx, cy = d.x.median(), d.y.median()
    out = [g[["x", "y"]].to_numpy()[:POINTS] - (cx, cy) for _, g in d.groupby("trajectory") if len(g) >= 6 and (np.diff(g.frame) == 1).all()]
    out = [g for g in out if (np.abs(g) < SIDE / 2).all()]
    return sorted(out, key=len, reverse=True)[:TRACKS]


def main() -> None:
    fig = plt.figure(figsize=(8.4, 4.7), dpi=100)
    fig.text(.5, .94, "Real molecules in living human cells", ha="center", fontsize=15, fontweight="bold", color=INK)
    fig.text(.5, .025, "Each line is one molecule. The floor is its position in the cell; height is time. One cell on each side.", ha="center", fontsize=9, color=MUTED)
    axes, moving = [], []
    for i, (title, name, color) in enumerate(CELLS):
        ax = fig.add_axes((.01 + .49 * i, .05, .49, .85), projection="3d")
        ax.set_title(title, fontsize=11, color=color, fontweight="bold", y=.97)
        ax.set(xlim=(-SIDE / 2, SIDE / 2), ylim=(-SIDE / 2, SIDE / 2), zlim=(0, (POINTS - 1) * STEP_MS))
        ax.set_box_aspect((1, 1, .75))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_zticks([0, 40, 80])
        ax.set_zlabel("time (ms)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((.95, .96, .97, 1))
        for q in tracks(name):
            line, = ax.plot([], [], [], color=color, linewidth=1.6, alpha=.75)
            shadow, = ax.plot([], [], [], color="#9aa4ae", linewidth=.8, alpha=.6)
            dot, = ax.plot([], [], [], "o", color=color, markersize=3.2, markeredgewidth=0)
            moving.append((q, line, shadow, dot))
        print(title, "tracks shown", sum(1 for _ in tracks(name)))
        axes.append(ax)

    def draw(k: int):
        n = min(k // 2 + 1, POINTS)
        for q, line, shadow, dot in moving:
            z = np.arange(len(q)) * STEP_MS
            line.set_data_3d(*q[:n].T, z[:n])
            shadow.set_data_3d(*q[:n].T, np.zeros(min(n, len(q))))
            j = min(n, len(q)) - 1
            dot.set_data_3d([q[j, 0]], [q[j, 1]], [z[j]])
        for ax in axes:
            ax.view_init(elev=20, azim=-60 + 28 * np.sin(2 * np.pi * k / 60))
        return []

    out = ROOT / "docs/figures/real_tracks_3d.gif"
    FuncAnimation(fig, draw, frames=60).save(out, writer=PillowWriter(fps=12))
    print(round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
