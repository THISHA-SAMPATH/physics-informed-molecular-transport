"""Simulation of camera motion blur for drift-diffusion tracks (2-D), by sub-frame integration.

Each frame interval dt is split into ``substeps`` steps. The particle follows exact Brownian increments
with constant drift; the observed position of frame k is the mean of the sub-step positions inside the
illumination window [start, start + pulse) of that frame, plus i.i.d. Gaussian localisation noise sigma.
This is the observation model of Berglund (2010, Eq. 6) with a rectangular shutter function, so the blur
coefficient is R = pulse / (6 dt) (``src.physics.motion_blur``). The discretisation error is O(dt / substeps).

pulse = 0 gives instantaneous sampling at ``start`` (no blur).
"""

from __future__ import annotations

import math

import numpy as np


def simulate_blurred_drift_diffusion(*, n: int, dt: float, d: float, velocity: float, angle: float, sigma: float,
                                     pulse: float, rng: np.random.Generator, start: float = 0.0,
                                     substeps: int = 100) -> np.ndarray:
    """Return observed positions, shape (n, 2), in the same length unit as sqrt(d * dt)."""
    if n < 1 or dt <= 0 or d < 0 or sigma < 0 or substeps < 1:
        raise ValueError("invalid simulation parameters")
    if not (0.0 <= start and start + pulse <= dt + 1e-12):
        raise ValueError("illumination window must lie inside the frame interval")
    h = dt / substeps
    drift = np.array([velocity * math.cos(angle), velocity * math.sin(angle)]) * h
    steps = rng.normal(0.0, math.sqrt(2.0 * d * h), size=(n * substeps, 2)) + drift
    pos = np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)])[:-1].reshape(n, substeps, 2)
    t = (np.arange(substeps) + 0.5) * h
    if pulse > 0:
        w = (t >= start) & (t < start + pulse)
        if not w.any():
            raise ValueError("pulse shorter than one sub-step; increase substeps")
        obs = pos[:, w, :].mean(axis=1)
    else:
        obs = pos[:, min(int(start / h), substeps - 1), :]
    return obs + rng.normal(0.0, sigma, size=obs.shape)
