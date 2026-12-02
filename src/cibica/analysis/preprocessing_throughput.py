# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Numerical combination of preprocessing and fitting throughput."""

from __future__ import annotations

import warnings


def stage_sum_fps(ms_per_edge_image: float, fitting_fps: float) -> dict:
    """Stage-sum estimate of the rate of preprocessing and fitting in series.

    The two stages are timed separately; running in series, their latencies
    add, and the reciprocal of the sum estimates the rate of the two together.
    It is derived from the stage timings, not measured on a complete pipeline.

    Args:
        ms_per_edge_image: Preprocessing latency for one configuration.
        fitting_fps: Circle-fitting throughput, e.g. 340 fps at 500 triplets.

    Returns:
        dict: ``ms_preprocessing``, ``ms_fitting``, ``ms_total`` and
        ``stage_sum_fps``.

    Raises:
        ValueError: If ``fitting_fps`` is not positive.
    """
    if fitting_fps <= 0:
        raise ValueError("fitting_fps must be positive")
    ms_fitting = 1_000.0 / fitting_fps
    ms_total = ms_per_edge_image + ms_fitting
    return {
        "ms_preprocessing": ms_per_edge_image,
        "ms_fitting": ms_fitting,
        "ms_total": ms_total,
        "stage_sum_fps": 1_000.0 / ms_total,
    }


def end_to_end_fps(ms_per_edge_image: float, fitting_fps: float) -> dict:
    """Deprecated alias of :func:`stage_sum_fps`.

    Returns the same dict with the rate also under its former key
    ``end_to_end_fps``. The alias will be removed in the next major release.
    """
    warnings.warn(
        "end_to_end_fps is renamed stage_sum_fps: the rate is a stage-sum "
        "estimate, not measured end to end",
        DeprecationWarning,
        stacklevel=2,
    )
    out = stage_sum_fps(ms_per_edge_image, fitting_fps)
    return {**out, "end_to_end_fps": out["stage_sum_fps"]}
