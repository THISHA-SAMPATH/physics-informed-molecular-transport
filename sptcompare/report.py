"""One self-contained HTML report plus a table of movie values. All names from files are escaped; the page loads nothing from outside."""

from __future__ import annotations

import base64
from html import escape
import io
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .core import Comparison, Movie  # noqa: E402

INK, MUTED, COLORS = "#1f2328", "#59636e", ("#2a78d6", "#1baf7a")
STYLE = """body{font:16px/1.5 system-ui,sans-serif;color:#1f2328;background:#fff;max-width:46rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}.verdict{border:1px solid #d1d9e0;border-radius:8px;padding:1rem;font-size:1.1rem}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.4rem .6rem;border-bottom:1px solid #d1d9e0}img{max-width:100%}small,.muted{color:#59636e}"""


def plain(text: str) -> str:
    """Neutral text for matplotlib, which would otherwise read $...$ as mathematics."""
    return text.replace("$", r"\$")[:40]


def count(n: int | None) -> str:
    return "over a million" if n is None else f"{n:,}"


def number(p: float) -> str:
    return "less than 0.001" if p < .001 else f"{p:.3f}"


def figure(movies: list[Movie], c: Comparison) -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = ["DejaVu Sans"] + [f for f in ("Yu Gothic", "Hiragino Sans", "Noto Sans CJK JP", "MS Gothic") if f in have]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    rng = np.random.default_rng(0)
    for i, g in enumerate(c.groups):
        v = np.exp([m.mean for m in movies if m.group == g])
        ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=46, color=COLORS[i], edgecolor="white", linewidth=1, zorder=3)
        ax.hlines(np.exp(np.log(v).mean()), i - .24, i + .24, color=INK, linewidth=2, zorder=4)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 1.5, 2, 3, 4, 5, 6, 8), numticks=30))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0, 1], [f"{plain(g)}\n{n} movies" for g, n in zip(c.groups, c.n_movies)], color=INK)
    ax.set_xlim(-.6, 1.6)
    ax.set_ylabel("Typical squared step (file units²)", color=MUTED)
    ax.tick_params(colors=MUTED, which="both")
    ax.grid(axis="y", color="#e6e9ec", linewidth=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    b = io.BytesIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Glyph")  # a letter that no installed font has is drawn as a box; the page text still shows it
        fig.tight_layout()
        fig.savefig(b, format="png")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def html(movies: list[Movie], c: Comparison, notes: list[str], version: str, min_points: int) -> str:
    items = lambda x: "<ul>" + "".join(f"<li>{escape(t)}</li>" for t in x) + "</ul>"  # noqa: E731
    a, b = map(escape, c.groups)
    rows = "".join(f"<tr><td>{r:g} times</td><td>{count(n)}</td><td>{count(m)}</td></tr>" for r, (n, m) in c.needed.items())
    rep = ""
    if c.replicate_result and c.replicate_result["p"] is not None:
        q = c.replicate_result
        rep = (f"<h2>Across days or experiments</h2><p>With one value per replicate ({q['n'][0]} and {q['n'][1]}, {'paired' if q['paired'] else 'not paired'}): "
               f"ratio {q['ratio']:.2f}, p = {number(q['p'])}. This is the stricter test; if it disagrees with the result above, trust this one more.</p>")
    trap = ""
    if (c.p_if_tracks_counted < .05) != c.different:
        trap = f"<p>Counting every track as independent would have given p = {number(c.p_if_tracks_counted)}, the opposite conclusion. Tracks of one movie are not independent, so that number is not valid.</p>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{a} and {b}</title><style>{STYLE}</style></head><body>
<h1>{a} compared with {b}</h1><p class="verdict">{escape(c.verdict)}</p>
<p>p = {number(c.p)}, from {c.n_movies[0]} and {c.n_movies[1]} movies ({c.n_tracks[0]:,} and {c.n_tracks[1]:,} tracks).</p>{trap}
<img alt="Typical squared step of every movie in both groups; the lines are group averages" src="data:image/png;base64,{figure(movies, c)}">
<p><small>One dot is one movie. Lines are group averages.</small></p>{rep}
{'<h2>Please check</h2>' + items(c.warnings) if c.warnings else ''}
<h2>How many movies would be needed?</h2><p>Movies per group for an 80% chance of finding a true change, from the spread in this data.</p>
<table><tr><th>True change</th><th>Best guess</th><th>Careful plan</th></tr>{rows}</table>
<p class="muted">The spread is estimated from few movies, so the best guess can be too low. The careful plan uses the upper 80% limit of the spread.</p>
{'<h2>Left out</h2>' + items(notes) if notes else ''}
<h2>Method</h2><p class="muted">Each track gives the logarithm of its mean squared step between neighbouring frames (tracks with at least {min_points} positions). Each movie gives the average over its tracks.
Groups are compared by Welch's t-test on movies. The squared step contains localization noise as well as motion: compare only movies taken with the same frame time, pixel size and brightness.
A difference in this number does not say which kind of motion changed. sptcompare {escape(version)}.</p></body></html>"""


def table(movies: list[Movie]) -> pd.DataFrame:
    """Values per movie. A leading quote stops spreadsheet programs from running a name as a formula."""
    safe = lambda t: "'" + t if t[:1] in ("=", "+", "-", "@", "\t", "\r") else t  # noqa: E731
    return pd.DataFrame([{"group": safe(m.group), "movie": safe(m.name), "replicate": safe(m.replicate), "files": safe("; ".join(m.files)), "tracks": len(m.values),
                          "mean_ln_squared_step": m.mean, "typical_squared_step": math.exp(m.mean)} for m in movies])


def write(folder: Path, movies: list[Movie], c: Comparison, notes: list[str], version: str, min_points: int, force: bool = False) -> list[Path]:
    paths = [folder / "report.html", folder / "movies.csv"]
    old = [p.name for p in paths if p.exists()]
    if old and not force:
        raise FileExistsError(f"{folder} already holds {' and '.join(old)}; choose another folder or add --force")
    folder.mkdir(parents=True, exist_ok=True)
    paths[0].write_text(html(movies, c, notes, version, min_points), encoding="utf-8")
    table(movies).to_csv(paths[1], index=False)
    return paths
