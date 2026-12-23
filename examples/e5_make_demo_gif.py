"""Animated example of the E5 pipeline: simulated microscope video on the left, the tracks found by the program on the right. Practice seed."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from examples import e5_video as v  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/e5_demo_v1")
out.mkdir(parents=True, exist_ok=True)
cam, tr = v.Camera(), v.Tracker()
im, _ = v.simulate_video(motion="brownian", d=0.08, density=9, photons=600, exposure=0.2, frames=60, rng=np.random.default_rng(99990006))
loc = v.localise(im, cam, tr)
tracks = v.link(loc, tr)
w = cam.size * cam.pixel
fig, ax = plt.subplots(1, 2, figsize=(9, 4.9), dpi=80)
pics = [a.imshow(im[0], cmap="gray", vmin=0, vmax=np.quantile(im, 0.9995), extent=(0, w, w, 0)) for a in ax]
ax[0].set_title("Simulated microscope video")
ax[1].set_title("Tracks found by the program")
for a in ax:
    a.set(xticks=[], yticks=[])
    a.plot([w - 2.5, w - 0.5], [w - 0.6] * 2, color="white", lw=3)
    a.text(w - 1.5, w - 0.9, "2 µm", color="white", ha="center", va="bottom", fontsize=9)
lines = [ax[1].plot([], [], lw=1.6, color="#5aa9ff")[0] for _ in tracks]
dots = ax[1].plot([], [], "o", mfc="none", mec="#ffb000", ms=10, mew=1.4)[0]
note = fig.text(0.5, 0.03, "", ha="center")


def draw(f):
    for p in pics:
        p.set_data(im[f])
    x, y = [], []
    for ln, t in zip(lines, tracks):
        fr = loc["frame"][t]
        k = t[fr <= f]
        show = k.size and f <= fr[-1] + 5
        ln.set_data(loc["x"][k] if show else [], loc["y"][k] if show else [])
        now = t[fr == f]
        x += list(loc["x"][now])
        y += list(loc["y"][now])
    dots.set_data(x, y)
    note.set_text(f"Simulated data   |   time {f * cam.dt:.2f} s")


FuncAnimation(fig, draw, frames=len(im)).save(out / "video_to_tracks.gif", writer=PillowWriter(fps=10))
draw(45)
fig.savefig(out / "video_to_tracks_frame.png")
print(len(tracks), "tracks ->", out)
