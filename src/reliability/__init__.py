"""Reliability diagnostics (Milestone 3): trajectory quality and parameter identifiability.

These modules compute *diagnostics*, not classifier features. They read observed
trajectory data only (``track_id``, ``frame``, ``x``, ``y``, ``time``) and never
simulator labels or hidden parameters.
"""
