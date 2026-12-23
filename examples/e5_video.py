"""E5: simulated single-molecule videos, and a standard detect - fit - link pipeline (docs/e5_video/specification.md).

Kept outside ``src`` because the freezes of Milestone 13, E1 and E2 cover every file in ``src``.

Video     2-D motion with fine sub-steps, averaged over the exposure (motion blur); pixel-integrated Gaussian PSF; Poisson photons, uniform
          background and Gaussian camera read noise. Particles bleach, blink, and enter or leave the field.
Detect    matched Gaussian filter minus its local mean, robust noise level, threshold, local maxima.
Fit       maximum likelihood (Poisson, with the read-noise variance added to data and model) for x, y, photons, background and width.
          The precision of each spot is the Cramer-Rao bound at the fitted values.
Link      frame-to-frame optimal assignment of squared distance per frame of gap, with a maximum search radius and gap closing.

The tracker sees only the images and camera constants. Units: um, s, photons.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.special import erf


@dataclass(frozen=True)
class Camera:
    pixel: float = 0.1  # um
    size: int = 128  # pixels per side
    dt: float = 0.05  # s
    psf: float = 0.12  # um, SD of the Gaussian PSF
    background: float = 5.0  # photons per pixel per frame
    read_noise: float = 1.5  # SD, photons
    substeps: int = 20  # per frame


@dataclass(frozen=True)
class Tracker:
    threshold: float = 5.0  # detection threshold in robust noise SDs of the filtered image
    box: int = 9  # fit window, pixels
    radius: float = 0.9  # um, maximum displacement per frame
    max_gap: int = 3  # frames between linked detections
    min_length: int = 10  # detections


def simulate_video(*, motion: str, d: float, density: int, photons: float, exposure: float, frames: int, rng: np.random.Generator,
                   cam: Camera = Camera(), kappa_dt: float = 0.3, peclet: float = 2.0, life: float = 60.0, p_blink: float = 0.02):
    """(images, truth). ``density`` is the mean number of emitting particles in the field; ``exposure`` is a fraction of the frame.

    Truth arrays have shape (particles, frames): mean x and y over the exposure, and whether the particle emits in that frame.
    A bleached particle is replaced at a random place, so that the density stays constant.
    """
    s, width = cam.substeps, cam.size * cam.pixel
    h, margin = cam.dt / s, 1.0
    side = width + 2 * margin
    n_open = max(int(round(exposure * s)), 1)
    n_slots = rng.poisson(density * (side / width) ** 2)
    xs, ys, on = [], [], []
    for _ in range(n_slots):
        start = 0
        while start < frames:
            length = min(int(rng.geometric(1.0 / life)), frames - start)
            origin = rng.uniform(-margin, width + margin, size=2)
            steps = rng.normal(size=(length * s, 2))
            if motion == "confined":
                kappa = kappa_dt / cam.dt
                a, sd = math.exp(-kappa * h), math.sqrt(d / kappa)
                rel = np.empty_like(steps)
                rel[0] = sd * steps[0]
                q = sd * math.sqrt(1 - a * a)
                for i in range(1, len(rel)):
                    rel[i] = a * rel[i - 1] + q * steps[i]
                pos = origin + rel
            else:
                v = 2 * peclet * math.sqrt(d / (40 * cam.dt)) if motion == "directed" else 0.0
                ang = rng.uniform(-math.pi, math.pi)
                pos = origin + np.cumsum(math.sqrt(2 * d * h) * steps + v * h * np.array([math.cos(ang), math.sin(ang)]), axis=0)
            full = np.full((frames, s, 2), np.nan)
            full[start:start + length] = pos.reshape(length, s, 2)
            xs.append(full[:, :n_open, 0])
            ys.append(full[:, :n_open, 1])
            on.append((np.arange(frames) >= start) & (np.arange(frames) < start + length) & (rng.random(frames) >= p_blink))
            start += length
    xs, ys, on = (np.array(v) for v in (xs, ys, on))
    edges = np.arange(cam.size + 1) * cam.pixel
    images = np.empty((frames, cam.size, cam.size), dtype=np.float32)
    for f in range(frames):
        k = np.flatnonzero(on[:, f]) if len(on) else np.array([], int)
        mu = np.full((cam.size, cam.size), cam.background)
        if k.size:
            gx, gy = (np.diff(erf((edges - p[k, f].reshape(-1, 1)) / (math.sqrt(2) * cam.psf)), axis=1) / 2 for p in (xs, ys))
            mu = mu + photons / n_open * (gy.T @ gx)
        images[f] = rng.poisson(mu) + rng.normal(0.0, cam.read_noise, mu.shape)
    truth = {"x": xs.mean(axis=2) if len(xs) else xs, "y": ys.mean(axis=2) if len(ys) else ys, "on": on}
    return images, truth


def _model(p: np.ndarray, c: np.ndarray):
    """Pixel means and derivatives for x, y, N, b, s (pixel units); c holds the pixel centres. Shapes (K, B, B) and (K, 5, B, B)."""
    x, y, n, b, s = p.T
    r = math.sqrt(2.0)

    def axis(m):
        u, v = ((c + e - m[:, None]) / s[:, None] for e in (0.5, -0.5))
        pu, pv = (np.exp(-0.5 * w * w) / math.sqrt(2 * math.pi) for w in (u, v))
        return (erf(u / r) - erf(v / r)) / 2, -(pu - pv) / s[:, None], -(u * pu - v * pv) / s[:, None]

    (ex, dx, sx), (ey, dy, sy) = axis(x), axis(y)
    o = lambda a, q: a[:, :, None] * q[:, None, :]  # noqa: E731
    e = o(ey, ex)
    nn = n[:, None, None]
    return nn * e + b[:, None, None], np.stack([nn * o(ey, dx), nn * o(dy, ex), e, np.ones_like(e), nn * (o(ey, sx) + o(sy, ex))], axis=1)


def fit_spots(patches: np.ndarray, cam: Camera, iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Fisher scoring for all patches together. Returns parameters (x, y, N, b, s in pixels) and the bound on the SD of x and y (pixels)."""
    k, m, _ = patches.shape
    c = np.arange(m) - (m - 1) / 2.0
    v = cam.read_noise**2
    border = np.concatenate([patches[:, 0], patches[:, -1], patches[:, 1:-1, 0], patches[:, 1:-1, -1]], axis=1)
    b = np.maximum(np.median(border, axis=1), 0.1)
    n = np.maximum((patches - b[:, None, None]).sum(axis=(1, 2)), 10.0)
    p = np.column_stack([np.zeros(k), np.zeros(k), n, b, np.full(k, cam.psf / cam.pixel)])
    lo, hi = np.array([-2.5, -2.5, 1.0, 0.01, 0.6]), np.array([2.5, 2.5, 1e6, 1e4, 4.0])
    limit = np.array([0.5, 0.5, np.inf, np.inf, 0.3])
    data = np.maximum(patches + v, 0.0)
    for _ in range(iterations):
        mu, g = _model(p, c)
        w = 1.0 / (mu + v)
        info = np.einsum("kiab,kjab,kab->kij", g, g, w)
        grad = np.einsum("kiab,kab->ki", g, data * w - 1.0)
        info[:, range(5), range(5)] *= 1 + 1e-9
        step = np.clip(np.linalg.solve(info, grad[:, :, None])[:, :, 0], -limit, limit)
        p = np.clip(p + step, lo, hi)
    mu, g = _model(p, c)
    info = np.einsum("kiab,kjab,kab->kij", g, g, 1.0 / (mu + v))
    var = np.linalg.pinv(info, hermitian=True)[:, [0, 1], [0, 1]]
    return p, np.sqrt(np.maximum(var.mean(axis=1), 0.0))


def detect(image: np.ndarray, cam: Camera, tr: Tracker) -> np.ndarray:
    """Pixel (row, column) of candidate spots."""
    s = cam.psf / cam.pixel
    smooth = gaussian_filter(image.astype(float), s)
    f = smooth - uniform_filter(smooth, 2 * tr.box + 1)
    noise = 1.4826 * np.median(np.abs(f - np.median(f)))
    peak = (f == maximum_filter(f, size=5)) & (f > tr.threshold * noise)
    q = tr.box // 2
    rc = np.argwhere(peak)
    return rc[((rc >= q) & (rc < cam.size - q)).all(axis=1)]


def localise(images: np.ndarray, cam: Camera, tr: Tracker) -> dict[str, np.ndarray]:
    q, found, patches = tr.box // 2, [], []
    for f, im in enumerate(images):
        for r, c in detect(im, cam, tr):
            found.append((f, r, c))
            patches.append(im[r - q:r + q + 1, c - q:c + q + 1])
    keys = ("frame", "x", "y", "photons", "sd", "width")
    if not found:
        return {k: np.array([], dtype=int if k == "frame" else float) for k in keys}
    found = np.array(found)
    p, sd = fit_spots(np.array(patches, dtype=float), cam)
    ok = (np.abs(p[:, :2]).max(axis=1) < 2.0) & (p[:, 4] > 0.61) & (p[:, 4] < 3.9) & np.isfinite(sd) & (sd > 0) & (sd < 2.0)
    return {"frame": found[ok, 0], "x": (found[ok, 2] + p[ok, 0] + 0.5) * cam.pixel, "y": (found[ok, 1] + p[ok, 1] + 0.5) * cam.pixel,
            "photons": p[ok, 2], "sd": sd[ok] * cam.pixel, "width": p[ok, 4] * cam.pixel}


def link(loc: dict[str, np.ndarray], tr: Tracker) -> list[np.ndarray]:
    """Tracks as arrays of localisation indices."""
    tracks: list[list[int]] = []
    active: list[int] = []
    frames = loc["frame"]
    for f in np.unique(frames):
        new = np.flatnonzero(frames == f)
        active = [t for t in active if f - frames[tracks[t][-1]] <= tr.max_gap]
        used = set()
        if active:
            last = np.array([tracks[t][-1] for t in active])
            gap = (f - frames[last]).astype(float)
            d2 = ((loc["x"][last, None] - loc["x"][new]) ** 2 + (loc["y"][last, None] - loc["y"][new]) ** 2) / gap[:, None]
            r2 = tr.radius**2
            cost = np.hstack([np.where(d2 <= r2, d2, 1e6), np.where(np.eye(len(active)) > 0, r2, 1e6)])  # own dummy: no link
            for i, j in zip(*linear_sum_assignment(cost)):
                if j < len(new) and d2[i, j] <= r2:
                    tracks[active[i]].append(int(new[j]))
                    used.add(int(new[j]))
        for j in new:
            if int(j) not in used:
                active.append(len(tracks))
                tracks.append([int(j)])
    return [np.array(t) for t in tracks if len(t) >= tr.min_length]


def match_truth(loc: dict[str, np.ndarray], truth: dict, tolerance: float = 0.3) -> np.ndarray:
    """Particle index of each localisation (-1 if none). For scoring only."""
    owner = np.full(loc["frame"].size, -1)
    for f in np.unique(loc["frame"]):
        i, k = np.flatnonzero(loc["frame"] == f), np.flatnonzero(truth["on"][:, f])
        if not k.size:
            continue
        dist = np.hypot(loc["x"][i, None] - truth["x"][k, f], loc["y"][i, None] - truth["y"][k, f])
        for a, b in zip(*linear_sum_assignment(np.minimum(dist, 10 * tolerance))):
            if dist[a, b] <= tolerance:
                owner[i[a]] = k[b]
    return owner


def true_links(loc: dict[str, np.ndarray], owner: np.ndarray, tr: Tracker) -> list[np.ndarray]:
    """The same localisations linked by true identity, cut at gaps the linker could not close either."""
    out = []
    for p in np.unique(owner[owner >= 0]):
        i = np.flatnonzero(owner == p)
        out += [s for s in np.split(i, np.flatnonzero(np.diff(loc["frame"][i]) > tr.max_gap) + 1) if s.size >= tr.min_length]
    return out
