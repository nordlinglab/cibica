#!/usr/bin/env python
# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Time every fitting method per region of the second-circle experiment.

Samples 2,000 two-circle and 2,000 single-circle regions from the crop table
of ``run_two_circle.py``, re-cuts each from its source image and times every
method on it, one process on one thread
(``cibica.experiments.two_circle_timing``). Writes
``TwoCircle_RegionTiming.csv`` (one row per region) and
``TwoCircle_RegionTiming_summary.csv`` (median, mean and 99th percentile per
method and region class) to ``--output``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cibica._cli_types import nonnegative_int, positive_int
from cibica.parallel import pin_compute_threads

DEFAULT_DATA = Path("data") / "external"
DEFAULT_OUTPUT = Path("results") / "tables"


def main(
    crops_csv: Path,
    data: Path = DEFAULT_DATA,
    sample: int = 2000,
    n_triplets: int = 500,
    seed: int = 42,
    warmup: int = 20,
    output: Path = DEFAULT_OUTPUT,
) -> None:
    """Time the sampled regions, print the medians and write both tables."""
    pin_compute_threads()
    import pandas as pd

    from cibica.experiments.two_circle_timing import (
        METHODS,
        summarise_region_timing,
        time_two_circle_regions,
    )

    crops = pd.read_csv(crops_csv)
    table = time_two_circle_regions(
        crops, data, sample=sample, n_triplets=n_triplets, seed=seed, warmup=warmup
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "TwoCircle_RegionTiming.csv"
    table.to_csv(path, index=False)
    summary_path = output / "TwoCircle_RegionTiming_summary.csv"
    summarise_region_timing(table).to_csv(summary_path)
    print(f"{len(table)} regions timed")
    for flag, group in table.groupby("two_circle"):
        label = "two-circle" if flag else "single-circle"
        med = group[list(METHODS)].median()
        print(
            f"{label} (n={len(group)}): median ms "
            + ", ".join(f"{m} {med[m]:.3f}" for m in METHODS)
            + f"; mean ms CIBICA {group['CIBICA'].mean():.3f}, "
            f"RCD {group['RCD'].mean():.3f}"
        )
    print(f"  Saved: {path}")
    print(f"  Saved: {summary_path}")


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
    parser.add_argument(
        "--sample",
        type=positive_int,
        default=2000,
        metavar="N",
        help="regions per class, two-circle and single-circle (default: 2000)",
    )
    parser.add_argument(
        "--n-triplets",
        type=positive_int,
        default=500,
        metavar="N",
        help="CIBICA's triplets per run (default: 500)",
    )
    parser.add_argument(
        "--seed", type=nonnegative_int, default=42, help="seed (default: 42)"
    )
    parser.add_argument(
        "--warmup",
        type=nonnegative_int,
        default=20,
        metavar="N",
        help="regions run once untimed first (default: 20)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help=f"output directory (default: {DEFAULT_OUTPUT})",
    )
    arguments = parser.parse_args()
    main(
        crops_csv=arguments.crops_csv or _latest_crops(arguments.tables),
        data=arguments.data,
        sample=arguments.sample,
        n_triplets=arguments.n_triplets,
        seed=arguments.seed,
        warmup=arguments.warmup,
        output=arguments.output,
    )
