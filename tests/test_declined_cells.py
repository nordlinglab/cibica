# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Cells in which a method returns no circle are listed, with their run counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cibica.analysis.tables import save_declined_cells
from cibica.study_config import METHODS


def _results(replicates=100):
    n_images, n_configs = 3, 2
    out = {
        "config_names": ["GL70", "GL72"],
        "filenames": ["a", "b", "c"],
        "replicates": replicates,
    }
    for m in METHODS:
        out[f"Jaccard_{m}"] = np.full((n_images, n_configs), 0.9)
        out[f"Declined_{m}"] = np.zeros((n_images, n_configs))
    out["Declined_RCD"][1, 0] = 0.97  # 97 of 100 runs without a circle
    out["Jaccard_RCD"][1, 0] = 0.003
    out["Declined_HOUGH"][2, 1] = 1.0  # deterministic: its single run
    out["Jaccard_HOUGH"][2, 1] = 0.0
    return out


def test_only_cells_with_a_declined_run_are_listed(tmp_path):
    table = save_declined_cells(_results(), output_dir=tmp_path, tag="t")
    assert list(zip(table.Method, table.Filename, table.Config, strict=True)) == [
        ("HOUGH", "c", "GL72"),
        ("RCD", "b", "GL70"),
    ]
    written = pd.read_csv(tmp_path / "Declined_Cells_t.csv")
    pd.testing.assert_frame_equal(written, table.reset_index(drop=True))


def test_runs_are_counted_per_method(tmp_path):
    table = save_declined_cells(_results(), output_dir=tmp_path, tag="t").set_index(
        "Method"
    )
    assert table.loc["RCD", "Runs"] == 100
    assert table.loc["RCD", "Runs_declined"] == 97
    assert table.loc["RCD", "Jaccard_mean"] == 0.003
    assert table.loc["HOUGH", "Runs"] == 1
    assert table.loc["HOUGH", "Runs_declined"] == 1


def test_no_declined_cell_writes_the_header_only(tmp_path):
    results = _results()
    for m in METHODS:
        results[f"Declined_{m}"][:] = 0
    table = save_declined_cells(results, output_dir=tmp_path, tag="t")
    assert table.empty
    assert "Runs_declined" in pd.read_csv(tmp_path / "Declined_Cells_t.csv").columns
