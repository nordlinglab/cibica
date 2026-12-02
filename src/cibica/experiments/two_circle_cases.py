# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Regions of the second-circle experiment drawn in the article's figure.

Re-cuts each region of interest exactly as the experiment does (same crop
geometry, resampling, mask and internal boundary), reading the geometry and the
estimates from the experiment's crop table, so the figure shows the edge
points every method was given.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cibica.experiments.two_circle import (
    CropGeometry,
    crop_edge_points,
    load_datasets,
    resample_crop,
)

#: Regions of the article's figure, as ``dataset:image:target_id:radius``:
#: (a) a ring target of the calibration patterns, (b) overlapping disks of the
#: synthetic set, (c) an image of the GH set and (d) an image of the PCB set.
ARTICLE_CASES: tuple[str, ...] = (
    "calibration:ring3img4:31:14",
    "synthetic:im5_1_4:0:14",
    "gh:150:0:9",
    "pcb:79:0:11.5",
)

#: Datasets and CIBICA outcomes of the stratified gallery.
DATASETS: tuple[str, ...] = ("calibration", "synthetic", "gh", "my", "pcb")
OUTCOMES: tuple[str, ...] = ("target", "distractor", "neither")
#: Quantiles of the second-circle share ``q`` drawn per dataset and outcome.
QUANTILES: tuple[float, ...] = (0.25, 0.75)


@dataclass(frozen=True)
class CaseRegion:
    """One re-cut region with its crop-table row.

    Attributes:
        row: The region's row of the crop table.
        crop: Resampled grey-level crop.
        edge_points: Edge points ``[[row, col], ...]`` of the crop.
    """

    row: pd.Series
    crop: np.ndarray
    edge_points: np.ndarray


def named_cases(
    crops: pd.DataFrame, cases: list[str] | tuple[str, ...]
) -> pd.DataFrame:
    """Rows named ``dataset:image:target_id:target_radius_px``, in order.

    Raises:
        ValueError: If a name matches no region or more than one.
    """
    picked = []
    for case in cases:
        dataset, image, target_id, radius = case.split(":")
        match = crops[
            (crops["dataset"] == dataset)
            & (crops["image"].astype(str) == image)
            & (crops["target_id"] == int(target_id))
            & np.isclose(crops["target_radius_px"], float(radius))
        ]
        if len(match) != 1:
            raise ValueError(f"{case!r} matches {len(match)} regions, not one")
        picked.append(match.iloc[0])
    return pd.DataFrame(picked)


def stratified_cases(crops: pd.DataFrame) -> pd.DataFrame:
    """Two-circle regions per dataset and CIBICA outcome, at the ``q`` quartiles."""
    picked = []
    two = crops[crops["two_circle"]]
    for dataset in DATASETS:
        for outcome in OUTCOMES:
            group = two[(two["dataset"] == dataset) & (two["CIBICA_class"] == outcome)]
            group = group.sort_values(["q", "image", "target_id"]).reset_index(
                drop=True
            )
            for quantile in QUANTILES:
                if len(group):
                    picked.append(group.iloc[int(quantile * (len(group) - 1))])
    return pd.DataFrame(picked)


def recut_cases(cases: pd.DataFrame, data_dir: str | Path) -> list[CaseRegion]:
    """Re-cut every region of ``cases`` from its source image."""
    names = sorted(cases["dataset"].unique())
    datasets, _ = load_datasets(data_dir, names)
    paths = {
        (name, str(im.name)): im.path for name, d in datasets.items() for im in d.images
    }
    out = []
    for _, row in cases.iterrows():
        image = cv2.imread(
            str(paths[(str(row["dataset"]), str(row["image"]))]), cv2.IMREAD_GRAYSCALE
        )
        crop = resample_crop(
            image,
            CropGeometry(
                float(row["crop_x0"]), float(row["crop_y0"]), float(row["scale"])
            ),
        )
        _, _, edge_points = crop_edge_points(crop)
        out.append(CaseRegion(row, crop, edge_points))
    return out
