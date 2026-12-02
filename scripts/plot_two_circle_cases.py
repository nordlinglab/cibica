#!/usr/bin/env python
# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Draw regions with a second circular edge and CIBICA's estimate over them.

By default draws the four regions of the article's figure in one row, panels
(a)-(d) (``cibica.experiments.two_circle_cases.ARTICLE_CASES``). With
``--cases`` it draws the named regions instead, and with ``--gallery`` a
stratified gallery: per dataset and CIBICA outcome, the regions at the 25th
and 75th percentile of the second-circle share q.
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_DATA = Path("data") / "external"
DEFAULT_OUTPUT = Path("results") / "figures" / "TwoCircle_Cases.pdf"


def main(
    crops_csv: Path,
    data: Path = DEFAULT_DATA,
    cases: list[str] | None = None,
    gallery: bool = False,
    output: Path = DEFAULT_OUTPUT,
) -> None:
    """Select and re-cut the regions, then draw and save the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from cibica.experiments.two_circle_cases import (
        ARTICLE_CASES,
        DATASETS,
        OUTCOMES,
        QUANTILES,
        named_cases,
        recut_cases,
        stratified_cases,
    )
    from cibica.visualization.two_circle_cases import (
        plot_two_circle_cases,
        plot_two_circle_gallery,
    )

    crops = pd.read_csv(crops_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    if gallery:
        regions = recut_cases(stratified_cases(crops), data)
        plot_two_circle_gallery(
            regions, DATASETS, OUTCOMES, len(QUANTILES), path=output
        )
    else:
        regions = recut_cases(named_cases(crops, cases or list(ARTICLE_CASES)), data)
        plot_two_circle_cases(regions, path=output)
    print(f"  Saved: {output}")


def _latest_crops(directory: Path) -> Path:
    candidates = sorted(
        directory.glob("TwoCircle_Crops_*.csv"), key=lambda p: p.stat().st_mtime
    )
    if not candidates:
        raise FileNotFoundError(f"no TwoCircle_Crops_*.csv in {directory}")
    return candidates[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--crops-csv",
        type=Path,
        metavar="FILE",
        help="TwoCircle_Crops_<tag>.csv of run_two_circle.py",
    )
    source.add_argument(
        "--tables",
        type=Path,
        metavar="DIR",
        help="tables directory of run_two_circle.py; its newest crop table is used",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        metavar="DIR",
        help=f"root of the downloaded datasets (default: {DEFAULT_DATA})",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--cases",
        nargs="+",
        metavar="DATASET:IMAGE:TARGET_ID:RADIUS",
        help="draw these regions in one row instead of the article's four",
    )
    selection.add_argument(
        "--gallery",
        action="store_true",
        help="draw the stratified gallery instead of one row",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="FILE",
        help=f"output figure (default: {DEFAULT_OUTPUT})",
    )
    arguments = parser.parse_args()
    main(
        crops_csv=arguments.crops_csv or _latest_crops(arguments.tables),
        data=arguments.data,
        cases=arguments.cases,
        gallery=arguments.gallery,
        output=arguments.output,
    )
