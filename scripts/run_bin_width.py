#!/usr/bin/env python
# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Check whether CIBICA's selected circle depends on the consensus bin width.

Bins the same triplet hypotheses at 0.5, 1 and 2 px on every region of the
reference window and refines each modal bin with a fixed and a scaled inlier
band (``cibica.experiments.bin_width``). With ``--sweep-table`` the 1 px run is
compared with the study sweep's ``Jaccard_CIBICA_<tag>.csv``.

Writes ``Stats_BinWidth_Regions.csv`` (one row per region, width and band
rule) and ``Stats_BinWidth.txt`` (the printed summary) to ``--output``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from cibica._cli_types import nonnegative_int, positive_float, positive_int

DEFAULT_DATA = Path("data")
DEFAULT_OUTPUT = Path("results") / "tables"


def main(
    data: Path = DEFAULT_DATA,
    widths: list[float] | None = None,
    replicates: int = 100,
    seed: int = 42,
    max_frames: int | None = None,
    sweep_table: Path | None = None,
    output: Path = DEFAULT_OUTPUT,
) -> None:
    """Run the check, print the summary and write both outputs."""
    import cibica
    from cibica.experiments.bin_width import (
        MISMATCH,
        WIDTHS,
        reproduction_check,
        run_bin_width,
        summarise_bin_width,
    )
    from cibica.study_config import BEST_GL

    widths = list(widths or WIDTHS)
    df = run_bin_width(
        data,
        widths=widths,
        replicates=replicates,
        seed=seed,
        max_frames=max_frames,
    )
    header = (
        f"CIBICA bin-width stability, cibica {cibica.__version__}, seed {seed}, "
        f"{replicates} replicates, reference window {', '.join(BEST_GL)}, "
        f"run {datetime.now().isoformat(timespec='seconds')}\n"
    )
    check = ""
    if sweep_table is not None and max_frames is None:
        check = reproduction_check(df, sweep_table) + "\n"
    text = header + check + summarise_bin_width(df)
    print(text, end="")
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "Stats_BinWidth_Regions.csv", index=False)
    (output / "Stats_BinWidth.txt").write_text(text)
    print(f"  Saved: {output / 'Stats_BinWidth_Regions.csv'}")
    print(f"  Saved: {output / 'Stats_BinWidth.txt'}")
    if MISMATCH in check:
        raise SystemExit(
            "bin-width check: the 1 px run does not reproduce the study sweep"
        )


def _latest_sweep_table(directory: Path) -> Path:
    from cibica.analysis.per_configuration import latest_tag

    return directory / f"Jaccard_CIBICA_{latest_tag(directory)}.csv"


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
        "--widths",
        type=positive_float,
        nargs="+",
        default=None,
        metavar="W",
        help="bin widths in px; 1 is always added (default: 0.5 1 2)",
    )
    parser.add_argument(
        "--replicates",
        type=positive_int,
        default=100,
        metavar="N",
        help="runs per region; the study uses 100 (default: 100)",
    )
    parser.add_argument(
        "--seed", type=nonnegative_int, default=42, help="base seed (default: 42)"
    )
    parser.add_argument(
        "--max-frames",
        type=positive_int,
        default=None,
        metavar="N",
        help="use only the first N frames, for a quick test",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sweep-table",
        type=Path,
        default=None,
        metavar="FILE",
        help="Jaccard_CIBICA_<tag>.csv of the study sweep to check the 1 px run",
    )
    group.add_argument(
        "--sweep-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="tables directory of the study sweep; its newest run is checked",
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
        data=arguments.data,
        widths=arguments.widths,
        replicates=arguments.replicates,
        seed=arguments.seed,
        max_frames=arguments.max_frames,
        sweep_table=(
            _latest_sweep_table(arguments.sweep_dir)
            if arguments.sweep_dir is not None
            else arguments.sweep_table
        ),
        output=arguments.output,
    )
