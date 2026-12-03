# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""The consensus bin width and the inlier band are arguments of CIBICA.

Their defaults, 1 px and 1.5 px, are the values of cibica 3.0.0, so the
archived study run must be reproduced unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cibica.estimators.cibica import CIBICA, joint_mode_3d, modal_bin

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _hypotheses(seed=0, n=400):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(20.2, 0.6, n),
        rng.normal(18.7, 0.6, n),
        rng.normal(11.3, 0.4, n),
    )


def _ring(radius=11.0, centre=(24.3, 25.6), n=80, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    points = np.c_[
        centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)
    ]
    return np.round(points + rng.normal(0.0, noise, points.shape))


def test_unit_bin_is_the_whole_pixel_rounding_of_cibica_3():
    x, y, r = _hypotheses()
    cells = np.round(np.c_[r, x, y], 0)
    rows, counts = np.unique(cells, axis=0, return_counts=True)
    r0, x0, y0 = rows[np.argmax(counts)]
    assert joint_mode_3d(x, y, r) == (x0, y0, r0)
    assert joint_mode_3d(x, y, r, bin_width=1.0) == (x0, y0, r0)


@pytest.mark.parametrize("width", [0.5, 2.0])
def test_bin_centres_are_multiples_of_the_width(width):
    x, y, r = _hypotheses()
    mode = joint_mode_3d(x, y, r, bin_width=width)
    assert np.allclose(np.asarray(mode) / width, np.round(np.asarray(mode) / width))


def test_modal_bin_reports_votes_and_ties():
    x = np.array([1.0, 1.1, 5.0, 5.1, 9.0])
    y = np.zeros(5)
    r = np.full(5, 10.0)
    (mx, my, mr), votes, n_tied = modal_bin(x, y, r)
    assert votes == 2
    assert n_tied == 2  # bins at x = 1 and x = 5 both hold two
    assert (mx, my, mr) == (1.0, 0.0, 10.0)  # ties resolve to the smallest triple


@pytest.mark.parametrize("width", [0.0, -1.0])
def test_bin_width_must_be_positive(width):
    with pytest.raises(ValueError, match="bin_width"):
        joint_mode_3d(*_hypotheses(), bin_width=width)


def test_cibica_defaults_equal_explicit_values_of_cibica_3():
    coord = _ring()
    default = CIBICA(coord, rng=np.random.default_rng(7))
    explicit = CIBICA(
        coord, rng=np.random.default_rng(7), bin_width=1.0, inlier_band=1.5
    )
    assert default == explicit


def test_inlier_band_selects_the_refinement_points():
    coord = _ring(noise=0.0)
    coord = np.vstack([coord, [[24.0, 25.0], [30.0, 31.0]]])  # two interior outliers
    narrow = CIBICA(coord, rng=np.random.default_rng(3), inlier_band=1.5)
    wide = CIBICA(coord, rng=np.random.default_rng(3), inlier_band=30.0)
    assert narrow != wide


@pytest.mark.parametrize("band", [0.0, -1.5])
def test_inlier_band_must_be_positive(band):
    with pytest.raises(ValueError, match="inlier_band"):
        CIBICA(_ring(), rng=np.random.default_rng(0), inlier_band=band)


@pytest.mark.skipif(
    not (DATA / "Ground_Truth.csv").exists(), reason="example dataset not present"
)
def test_bin_width_check_reproduces_the_archived_run_at_the_default():
    """With w = 1 and tau = 1.5 the check replays the study sweep's CIBICA calls."""
    from cibica.experiments.bin_width import run_bin_width
    from cibica.experiments.frame_config_sweep import FrameConfigTask, _run_cell
    from cibica.preprocessing import get_preprocessing_configs

    frames, replicates = 2, 3
    df = run_bin_width(DATA, widths=(1.0,), replicates=replicates, max_frames=frames)
    ref = df[(df.w == 1.0) & (df.tau_rule == "fixed")]
    assert len(ref) == frames * 3

    truth = pd.read_csv(DATA / "Ground_Truth.csv")
    configs = get_preprocessing_configs()
    index = {c["name"]: i for i, c in enumerate(configs)}
    for row in ref.itertuples():
        rec = truth.iloc[row.frame]
        task = FrameConfigTask(
            data_dir=DATA,
            image_index=row.frame,
            config_index=index[row.config],
            filename=rec["Filename"],
            config=configs[index[row.config]],
            seed=42,
            n_triplets=500,
            replicates=replicates,
            x_ground_truth=float(rec["X"]),
            y_ground_truth=float(rec["Y"]),
            r_ground_truth=float(rec["R"]),
            edges="boundary",
        )
        _, _, _, per_method = _run_cell(task)
        assert row.jaccard_mean == pytest.approx(
            per_method["CIBICA"][0].mean(), abs=1e-12
        )


def test_modal_bin_sends_a_boundary_value_to_the_even_bin():
    """The documented rule: a value halfway between two centres goes to even."""
    from cibica.estimators import modal_bin

    (x, _y, _r), votes, _ = modal_bin(
        np.array([20.5, 20.5, 21.5]), np.zeros(3), np.full(3, 10.0)
    )
    assert (x, votes) == (20.0, 2)
    (x, _y, _r), votes, _ = modal_bin(
        np.array([21.5, 21.5, 20.5]), np.zeros(3), np.full(3, 10.0)
    )
    assert (x, votes) == (22.0, 2)
