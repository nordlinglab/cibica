#!/usr/bin/env python
# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Time RHT and RCD under each value of their ``select`` option.

Times ``first``, ``strongest``, ``all`` and ``first`` again on the regions of
the reference window, fastest of three passes on one core
(``cibica.experiments.select_timing``), and writes the unrounded rates to
``Stats_SelectTiming_<computer>.csv``.

Run it on an otherwise idle machine; it takes about 7 min. It is not a step
of ``reproduce_article.py``, whose total run time the article reports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cibica._cli_types import positive_int
from cibica.parallel import pin_compute_threads

DEFAULT_DATA = Path("data")
DEFAULT_OUTPUT = Path("results") / "tables"


def main(
    data: Path = DEFAULT_DATA,
    passes: int = 3,
    output: Path = DEFAULT_OUTPUT,
) -> Path:
    """Time every setting, print each rate as it is measured and write the CSV."""
    pin_compute_threads()
    from cibica.experiments.select_timing import (
        reference_edge_images,
        time_select_option,
    )
    from cibica.output_naming import computer_label

    def report(row: dict) -> None:
        print(
            f"{row['method']} {row['select']:<9} {row['seconds']:.3f} s for "
            f"{row['regions']} regions, {row['rate_per_s']:.4g} per s, "
            f"ratio to first {row['ratio_to_first']:.4g}",
            flush=True,
        )

    edges = reference_edge_images(data)
    table = time_select_option(edges, passes=passes, on_row=report)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"Stats_SelectTiming_{computer_label()}.csv"
    table.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        metavar="DIR",
        help=f"dataset directory (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--passes",
        type=positive_int,
        default=3,
        metavar="N",
        help="passes per setting; the fastest is kept (default: 3)",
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
    main(data=arguments.data, passes=arguments.passes, output=arguments.output)
