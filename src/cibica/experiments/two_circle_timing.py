# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Run time of every fitting method per region of the second-circle experiment.

:func:`cibica.experiments.two_circle.run_two_circle` records accuracy but no
run time. This module re-cuts sampled regions from the source images with the
geometry of the experiment's crop table, extracts the edge points as the
experiment does, and times every method on them with the experiment's
parameters, in one process on one thread.

CIBICA is timed through :func:`cibica.estimate.estimate`, as the other methods
are. The experiment itself calls
:func:`cibica.estimate.cibica_consensus_variants`, which also computes the
per-axis-median variant of the consensus ablation with its own refinement;
timing that call would charge the ablation to CIBICA.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from cibica.estimate import estimate
from cibica.experiments.two_circle import (
    CROP_SIDE,
    CropGeometry,
    crop_edge_points,
    resample_crop,
    source_image_paths,
)
from cibica.io import load_image
from cibica.study_config import RCD_STUDY_PARAMS, RHT_STUDY_PARAMS, RMAX, RMIN

#: Methods timed, in column order.
METHODS: tuple[str, ...] = ("CIBICA", "RCD", "RHT", "QI", "HOUGH")


def time_methods(
    gray: np.ndarray, n_triplets: int, rng: np.random.Generator
) -> dict[str, float] | None:
    """Wall-clock milliseconds of every method on one crop.

    Args:
        gray: Resampled grey-level crop.
        n_triplets: CIBICA's triplets per run.
        rng: Generator shared by the stochastic methods.

    Returns:
        dict | None: ``n_edge_points`` and the milliseconds of each method, or
        None when the crop has fewer than four edge points.
    """
    _mask, edge_u8, edgels = crop_edge_points(gray)
    if len(edgels) < 4:
        return None
    calls: dict[str, Callable[[], object]] = {
        "CIBICA": lambda: estimate(
            edgels,
            method="cibica",
            n_triplets=n_triplets,
            xmax=CROP_SIDE,
            ymax=CROP_SIDE,
            rmin=RMIN,
            rmax=RMAX,
            rng=rng,
        ),
        "RCD": lambda: estimate(edgels, method="rcd", rng=rng, **RCD_STUDY_PARAMS),
        "RHT": lambda: estimate(edgels, method="rht", rng=rng, **RHT_STUDY_PARAMS),
        "QI": lambda: estimate(edgels, method="qi"),
        "HOUGH": lambda: estimate(
            edge_u8,
            method="hough",
            minDist=300,
            param2=8,
            minRadius=RMIN,
            maxRadius=RMAX,
        ),
    }
    out: dict[str, float] = {"n_edge_points": float(len(edgels))}
    for method, call in calls.items():
        start = time.perf_counter()
        try:
            call()
        except Exception:  # a method that fails still took its time
            pass
        out[method] = (time.perf_counter() - start) * 1e3
    return out


def sample_regions(crops: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to ``n`` two-circle and ``n`` single-circle regions, without replacement."""
    sampler = np.random.default_rng(seed)
    parts = []
    for flag in (True, False):
        subset = crops[crops["two_circle"] == flag]
        take = min(n, len(subset))
        parts.append(subset.iloc[sampler.choice(len(subset), size=take, replace=False)])
    return pd.concat(parts, ignore_index=True)


def recut(row, images: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
    """The resampled crop of one crop-table row, from its source image."""
    image = images[(str(row.dataset), str(row.image))]
    return resample_crop(
        image, CropGeometry(float(row.crop_x0), float(row.crop_y0), float(row.scale))
    )


def time_two_circle_regions(
    crops: pd.DataFrame,
    data_dir: str | Path,
    *,
    sample: int = 2000,
    n_triplets: int = 500,
    seed: int = 42,
    warmup: int = 20,
) -> pd.DataFrame:
    """Time every method on sampled regions of the second-circle experiment.

    Args:
        crops: The experiment's ``TwoCircle_Crops_<tag>.csv``.
        data_dir: Root of the downloaded public datasets.
        sample: Regions per class (two-circle, single-circle).
        n_triplets: CIBICA's triplets per run.
        seed: Seed of the region sample and of the stochastic methods.
        warmup: The first regions are timed once untimed before their timing.

    Returns:
        pandas.DataFrame: One row per timed region with the identifiers of
        its crop-table row (dataset, image, target and target radius), the
        share ``q`` of edge points on the second circle, the number of edge
        points and the milliseconds of every method.
    """
    picked = sample_regions(crops, sample, seed)
    paths = source_image_paths(data_dir, picked["dataset"].unique())
    images: dict[tuple[str, str], np.ndarray] = {}
    for key in {(str(r.dataset), str(r.image)) for r in picked.itertuples()}:
        images[key] = load_image(paths[key], grayscale=True)

    rng = np.random.default_rng(seed)
    records = []
    for i, row in enumerate(picked.itertuples(index=False)):
        gray = recut(row, images)
        if i < warmup:
            time_methods(gray, n_triplets, rng)
        timed = time_methods(gray, n_triplets, rng)
        if timed is None:
            continue
        records.append(
            {
                "dataset": row.dataset,
                "image": row.image,
                "target_id": row.target_id,
                "target_radius_px": row.target_radius_px,
                "two_circle": bool(row.two_circle),
                "q": row.q,
                **timed,
            }
        )
    return pd.DataFrame(records)


def summarise_region_timing(table: pd.DataFrame) -> pd.DataFrame:
    """Median, mean and 99th percentile of every method, per region class."""
    return (
        table.groupby("two_circle")[list(METHODS)]
        .agg(["median", "mean", lambda s: s.quantile(0.99)])
        .rename(columns={"<lambda_0>": "p99"})
    )
