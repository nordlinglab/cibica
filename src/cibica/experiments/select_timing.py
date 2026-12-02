# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Run time of RHT and RCD under each value of their ``select`` option.

Each setting is timed on the edge images of the reference window (every frame
at GL70, GL72 and GL74) as the fastest of ``passes`` passes of a loop over the
regions, on one core. ``first`` is timed before and after the other settings,
so a drift of the machine during the run shows as a difference between the two
timings of ``first``. The rates are regions per second; the ratio of each
setting is taken to the first timing of ``first``.

The protocol differs from the per-frame timing of the method comparison
(:mod:`cibica.analysis.timing_statistics`), so the rates are comparable only
with each other.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cibica.estimate import detect_with_select
from cibica.preprocessing import get_preprocessing_configs, preprocess_green_level
from cibica.study_config import BEST_GL

#: Order in which the settings are timed; ``first`` opens and closes the run.
SETTINGS: tuple[str, ...] = ("first", "strongest", "all", "first")


def reference_edge_images(data_dir: str | Path) -> list[np.ndarray]:
    """Edge points of every frame at each configuration of the reference window."""
    data = Path(data_dir)
    configs = {c["name"]: c for c in get_preprocessing_configs()}
    edges = []
    for path in sorted((data / "black_sphere_ROI").glob("*.png")):
        image = cv2.imread(str(path))
        for name in BEST_GL:
            green = int(configs[name]["green_level"])
            edges.append(preprocess_green_level(image, green, edges="boundary")[2])
    return edges


def time_select_option(
    edges: Sequence[np.ndarray],
    *,
    methods: Sequence[str] = ("RHT", "RCD"),
    settings: Sequence[str] = SETTINGS,
    passes: int = 3,
    on_row: Callable[[dict], None] | None = None,
) -> pd.DataFrame:
    """Time every method under every ``select`` setting.

    Args:
        edges: Edge-point arrays, one per region.
        methods: Estimators to time, from ``"RHT"`` and ``"RCD"``.
        settings: ``select`` values in timing order.
        passes: Passes per setting; the fastest is kept.
        on_row: Called with each row as soon as it is measured.

    Returns:
        pandas.DataFrame: One row per method and timing, with the unrounded
        ``seconds`` of the fastest pass, ``rate_per_s`` (regions per second)
        and ``ratio_to_first`` (to the first timing of ``first``).
    """
    cv2.setNumThreads(1)
    rows = []
    for method in methods:
        name = method.lower()
        first_seconds = None
        for order, setting in enumerate(settings):
            runs = []
            for _ in range(passes):
                start = time.perf_counter()
                for i, e in enumerate(edges):
                    detect_with_select(
                        e, name, select=setting, rng=np.random.default_rng(i)
                    )
                runs.append(time.perf_counter() - start)
            seconds = min(runs)
            if first_seconds is None and setting == "first":
                first_seconds = seconds
            row = {
                "method": method,
                "order": order,
                "select": setting,
                "regions": len(edges),
                "passes": passes,
                "seconds": seconds,
                "rate_per_s": len(edges) / seconds,
                "ratio_to_first": (
                    seconds / first_seconds if first_seconds else float("nan")
                ),
            }
            rows.append(row)
            if on_row is not None:
                on_row(row)
    return pd.DataFrame(rows)
