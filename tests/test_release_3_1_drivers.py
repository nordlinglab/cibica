# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""The drivers added in 3.1.0: select timing, region timing and the cases figure."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"


def _ring(radius=11.0, centre=(24.0, 25.0), n=70):
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.round(
        np.c_[centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)]
    )


def test_select_timing_writes_unrounded_rates_and_ratios():
    from cibica.experiments.select_timing import time_select_option

    seen = []
    table = time_select_option(
        [_ring(), _ring(9.0)],
        methods=("RHT",),
        settings=("first", "strongest", "first"),
        passes=1,
        on_row=seen.append,
    )
    assert list(table["select"]) == ["first", "strongest", "first"]
    assert len(seen) == 3
    assert table.loc[0, "ratio_to_first"] == 1.0
    np.testing.assert_allclose(table["rate_per_s"], 2 / table["seconds"])
    # Unrounded: a rate is not an integer by construction.
    assert not np.allclose(table["rate_per_s"], np.round(table["rate_per_s"]))


def test_detect_with_select_accepts_all_and_rejects_other_methods():
    from cibica.estimate import detect_with_select

    detect_with_select(_ring(), "rcd", select="all", rng=0)
    with pytest.raises(ValueError, match="rht and rcd"):
        detect_with_select(_ring(), "qi")


def test_region_timing_summary_has_median_mean_and_p99():
    from cibica.experiments.two_circle_timing import METHODS, summarise_region_timing

    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "two_circle": [True, True, False, False],
            **{m: rng.random(4) for m in METHODS},
        }
    )
    summary = summarise_region_timing(table)
    assert set(summary.columns.get_level_values(1)) == {"median", "mean", "p99"}
    assert list(summary.index) == [False, True]


def test_time_methods_times_every_method_on_a_crop():
    from cibica.experiments.two_circle_timing import METHODS, time_methods

    crop = np.full((50, 50), 230, np.uint8)
    yy, xx = np.mgrid[:50, :50]
    crop[(yy - 25) ** 2 + (xx - 24) ** 2 <= 11**2] = 20
    out = time_methods(crop, 500, np.random.default_rng(0))
    assert out is not None
    assert out["n_edge_points"] > 20
    for method in METHODS:
        assert out[method] >= 0.0


@dataclass
class _Region:
    row: pd.Series
    crop: np.ndarray
    edge_points: np.ndarray


def _case(dataset="gh", outcome="target"):
    row = pd.Series(
        {
            "dataset": dataset,
            "image": "1",
            "CIBICA_class": outcome,
            "q": 0.3,
            "CIBICA_jaccard_target": 0.9,
            "target_x_crop": 24.5,
            "target_y_crop": 24.5,
            "target_r_crop": 11.5,
            "other_x_crop": 30.0,
            "other_y_crop": 24.5,
            "other_r_crop": 9.0,
            "CIBICA_x": 24.6,
            "CIBICA_y": 24.4,
            "CIBICA_r": 11.4,
        }
    )
    return _Region(row, np.zeros((50, 50), np.uint8), _ring())


def test_cases_figure_labels_one_panel_per_region(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from cibica.visualization.two_circle_cases import plot_two_circle_cases

    path = tmp_path / "cases.pdf"
    fig = plot_two_circle_cases([_case(), _case("pcb")], path=path)
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0].startswith("(a) gh") and titles[1].startswith("(b) pcb")
    assert path.stat().st_size > 0


def test_gallery_places_regions_by_dataset_and_outcome():
    import matplotlib

    matplotlib.use("Agg")
    from cibica.visualization.two_circle_cases import plot_two_circle_gallery

    fig = plot_two_circle_gallery(
        [_case("gh", "distractor")], ["gh", "pcb"], ["target", "distractor"], 2
    )
    visible = [ax for ax in fig.axes if ax.axison]
    assert len(visible) == 1
    assert visible[0].get_title().startswith("gh 1\ndistractor")


def test_named_cases_rejects_an_ambiguous_name():
    from cibica.experiments.two_circle_cases import named_cases

    crops = pd.DataFrame(
        {
            "dataset": ["gh", "gh"],
            "image": [150, 150],
            "target_id": [0, 0],
            "target_radius_px": [9.0, 9.0],
        }
    )
    with pytest.raises(ValueError, match="2 regions"):
        named_cases(crops, ["gh:150:0:9"])
    assert len(named_cases(crops.iloc[:1], ["gh:150:0:9"])) == 1


@pytest.mark.skipif(
    not (EXTERNAL / "zhao2021_circledetection").is_dir(),
    reason="public two-circle datasets not downloaded",
)
def test_recut_reproduces_the_edge_points_the_experiment_scored():
    """A region re-cut from the crop table gives the experiment's edge count."""
    tables = ROOT / "results" / "reproduction" / "two_circle" / "tables"
    archive = sorted(tables.glob("TwoCircle_Crops_*.csv"))
    if not archive:
        pytest.skip("no two-circle run in results/")
    from cibica.experiments.two_circle_cases import named_cases, recut_cases

    crops = pd.read_csv(archive[-1])
    regions = recut_cases(named_cases(crops, ["gh:150:0:9"]), EXTERNAL)
    assert len(regions[0].edge_points) == int(regions[0].row["n_edge_points"])


# ---------------------------------------------------------------------------
# An unreadable source image is reported by name, not as an AttributeError
# ---------------------------------------------------------------------------


def _missing_image_datasets(tmp_path):
    from types import SimpleNamespace

    image = SimpleNamespace(name="gone.png", path=tmp_path / "gone.png")
    return {"pcb": SimpleNamespace(images=[image])}, None


def _one_crop():
    return pd.DataFrame(
        [
            {
                "dataset": "pcb",
                "image": "gone.png",
                "crop_x0": 0.0,
                "crop_y0": 0.0,
                "scale": 1.0,
                "two_circle": flag,
            }
            for flag in (True, False)
        ]
    )


def test_bin_width_check_names_a_missing_frame(tmp_path):
    from cibica.experiments.bin_width import run_bin_width

    pd.DataFrame([{"Filename": "gone", "X": 1.0, "Y": 1.0, "R": 1.0}]).to_csv(
        tmp_path / "Ground_Truth.csv", index=False
    )
    with pytest.raises(FileNotFoundError, match="gone"):
        run_bin_width(tmp_path, widths=(1.0,), replicates=1)


def test_region_timing_names_a_missing_image(tmp_path, monkeypatch):
    from cibica.experiments import two_circle, two_circle_timing

    monkeypatch.setattr(
        two_circle,
        "load_datasets",
        lambda _dir, _names: _missing_image_datasets(tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="gone"):
        two_circle_timing.time_two_circle_regions(_one_crop(), tmp_path, sample=1)


def test_cases_figure_names_a_missing_image(tmp_path, monkeypatch):
    from cibica.experiments import two_circle, two_circle_cases

    monkeypatch.setattr(
        two_circle,
        "load_datasets",
        lambda _dir, _names: _missing_image_datasets(tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="gone"):
        two_circle_cases.recut_cases(_one_crop(), tmp_path)


def test_load_image_reads_greyscale_on_request(tmp_path):
    import cv2

    from cibica.io import load_image

    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), np.zeros((4, 5, 3), np.uint8))
    assert load_image(path).shape == (4, 5, 3)
    assert load_image(path, grayscale=True).shape == (4, 5)
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "gone.png", grayscale=True)


def test_time_methods_times_cibica_alone(monkeypatch):
    """The CIBICA column is the estimator, not the consensus-ablation call."""
    import cibica.experiments.two_circle_timing as timing

    seen = []
    real = timing.estimate

    def spy(data, method="cibica", **kwargs):
        seen.append(method)
        return real(data, method=method, **kwargs)

    monkeypatch.setattr(timing, "estimate", spy)
    crop = np.full((50, 50), 230, np.uint8)
    yy, xx = np.mgrid[:50, :50]
    crop[(yy - 25) ** 2 + (xx - 24) ** 2 <= 11**2] = 20
    timing.time_methods(crop, 500, np.random.default_rng(0))
    assert seen == ["cibica", "rcd", "rht", "qi", "hough"]
    assert not hasattr(timing, "cibica_consensus_variants")


def _fake_datasets(tmp_path):
    from cibica.experiments.two_circle import AnnotatedImage, LoadedDataset

    annotated = tmp_path / "im1.png"
    noise = tmp_path / "noise7.png"
    return {
        "synthetic": LoadedDataset(
            "synthetic", (AnnotatedImage("im1", annotated, ()),), (), (noise,)
        )
    }


def test_source_image_paths_resolves_noise_controls(monkeypatch, tmp_path):
    """Rows of ``<dataset>_noise`` map to the dataset's control images."""
    import cibica.experiments.two_circle as two_circle

    asked = []

    def fake_load(root, names):
        asked.extend(names)
        return _fake_datasets(tmp_path), None

    monkeypatch.setattr(two_circle, "load_datasets", fake_load)
    paths = two_circle.source_image_paths(tmp_path, ["synthetic_noise", "synthetic"])
    assert asked == ["synthetic"]
    assert paths[("synthetic", "im1")].name == "im1.png"
    assert paths[("synthetic_noise", "noise7")].name == "noise7.png"


def test_region_timing_keeps_noise_rows_and_the_target_radius(monkeypatch, tmp_path):
    """Single-circle samples include pure-noise rows; each row names its radius."""
    import cv2

    import cibica.experiments.two_circle as two_circle
    from cibica.experiments.two_circle_timing import time_two_circle_regions

    rng = np.random.default_rng(0)
    image = np.full((120, 120), 230, np.uint8)
    yy, xx = np.mgrid[:120, :120]
    image[(yy - 60) ** 2 + (xx - 60) ** 2 <= 22**2] = 20
    for name in ("im1.png", "noise7.png"):
        cv2.imwrite(str(tmp_path / name), image)
    monkeypatch.setattr(
        two_circle,
        "load_datasets",
        lambda root, names: (_fake_datasets(tmp_path), None),
    )
    crops = pd.DataFrame(
        {
            "dataset": ["synthetic", "synthetic_noise", "synthetic_noise"],
            "image": ["im1", "noise7", "noise7"],
            "target_id": [0, 0, 0],
            "target_radius_px": [11.5, 9.0, 14.0],
            "two_circle": [True, False, False],
            "q": [0.3, rng.random(), rng.random()],
            "crop_x0": [10.0, 10.0, 10.0],
            "crop_y0": [10.0, 10.0, 10.0],
            "scale": [0.5, 0.5, 0.5],
        }
    )
    table = time_two_circle_regions(crops, tmp_path, sample=5, warmup=0)
    assert sorted(table["dataset"]) == [
        "synthetic",
        "synthetic_noise",
        "synthetic_noise",
    ]
    assert sorted(table["target_radius_px"]) == [9.0, 11.5, 14.0]
