# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Regions with a second circular edge and CIBICA's estimate over them.

Draws each region with the annotated target (green), the nearest annotated
second circle (blue, dashed), the edge points (grey) and the CIBICA estimate
(red). The regions come re-cut from
:func:`cibica.experiments.two_circle_cases.recut_cases`; any object with
``row``, ``crop`` and ``edge_points`` attributes will do, so this module
imports no estimation code.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

TARGET_COLOR = "#1a9850"
SECOND_COLOR = "#2c7bb6"
ESTIMATE_COLOR = "#d7191c"
EDGE_COLOR = "0.6"


def draw_case(ax, region: Any, side: int = 50) -> None:
    """Draw one region, its annotated circles and the CIBICA estimate."""
    row = region.row
    ax.imshow(region.crop, cmap="gray", vmin=0, vmax=255)
    if len(region.edge_points):
        ax.plot(
            region.edge_points[:, 1],
            region.edge_points[:, 0],
            ".",
            color=EDGE_COLOR,
            ms=1.5,
        )
    circles = [
        (
            row["target_x_crop"],
            row["target_y_crop"],
            row["target_r_crop"],
            TARGET_COLOR,
            "-",
        ),
        (
            row["other_x_crop"],
            row["other_y_crop"],
            row["other_r_crop"],
            SECOND_COLOR,
            "--",
        ),
        (row["CIBICA_x"], row["CIBICA_y"], row["CIBICA_r"], ESTIMATE_COLOR, "-"),
    ]
    for x, y, r, colour, style in circles:
        if np.isfinite([x, y, r]).all():
            ax.add_patch(Circle((x, y), r, fill=False, ec=colour, ls=style, lw=1.2))
    ax.set_xlim(-0.5, side - 0.5)
    ax.set_ylim(side - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"{row['dataset']} {row['image']}\n{row['CIBICA_class']}, q={row['q']:.2f}, "
        f"J={row['CIBICA_jaccard_target']:.2f}",
        fontsize=6,
    )


def _legend(fig) -> None:
    fig.legend(
        handles=[
            plt.Line2D([], [], color=TARGET_COLOR, label="annotated target"),
            plt.Line2D(
                [], [], color=SECOND_COLOR, ls="--", label="nearest second circle"
            ),
            plt.Line2D([], [], color=ESTIMATE_COLOR, label="CIBICA estimate"),
            plt.Line2D(
                [], [], color=EDGE_COLOR, marker=".", ls="", label="edge points"
            ),
        ],
        loc="lower center",
        ncol=4,
        fontsize=7,
        frameon=False,
    )


def plot_two_circle_cases(
    regions: Sequence[Any], path: str | os.PathLike | None = None
):
    """The regions in one row, panels labelled (a), (b), ..., as in the article.

    Args:
        regions: Re-cut regions, in panel order.
        path: Where to save the figure; not saved when None.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    fig, axes = plt.subplots(1, len(regions), figsize=(1.75 * len(regions), 2.25))
    for k, (ax, region) in enumerate(zip(np.atleast_1d(axes), regions, strict=True)):
        draw_case(ax, region)
        ax.set_title(f"({chr(97 + k)}) " + ax.get_title(), fontsize=6)
    _legend(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if path is not None:
        fig.savefig(path)
    return fig


def plot_two_circle_gallery(
    regions: Sequence[Any],
    datasets: Sequence[str],
    outcomes: Sequence[str],
    per_outcome: int,
    path: str | os.PathLike | None = None,
):
    """Stratified gallery: one row per dataset, ``per_outcome`` panels per outcome.

    Args:
        regions: Re-cut regions, grouped by dataset and outcome in order.
        datasets: Row order.
        outcomes: Column-group order, matched against ``CIBICA_class``.
        per_outcome: Panels per dataset and outcome.
        path: Where to save the figure; not saved when None.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    columns = len(outcomes) * per_outcome
    fig, axes = plt.subplots(
        len(datasets), columns, figsize=(1.6 * columns, 1.9 * len(datasets))
    )
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    used: dict[tuple[str, str], int] = {}
    for region in regions:
        key = (str(region.row["dataset"]), str(region.row["CIBICA_class"]))
        k = used.get(key, 0)
        used[key] = k + 1
        ax = axes[datasets.index(key[0]), outcomes.index(key[1]) * per_outcome + k]
        ax.axis("on")
        draw_case(ax, region)
    _legend(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if path is not None:
        fig.savefig(path)
    return fig
