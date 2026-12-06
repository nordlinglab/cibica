# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Does CIBICA's selected circle depend on the width of the consensus bins?

On each region of the reference window (every frame at GL70, GL72 and GL74)
the triplets are drawn and the hypotheses filtered exactly as
:func:`cibica.estimators.CIBICA` does
(:func:`cibica.estimate.cibica_hypotheses`), with the generator of the study
sweep (the base seed keyed on frame, configuration and method, replicates drawn one
after another). The hypotheses of each replicate are binned with every width
``w`` (:func:`cibica.estimators.modal_bin`), and the modal bin is refined
(:func:`cibica.estimators.refine_circle`) on the edge points within the band
``tau``. Every width sees the same triplets, so a difference between widths is
caused by the bin alone.

``tau`` is taken two ways, because the support of a bin scales with ``w``:

* ``fixed``: ``tau = 1.5`` px, the package default;
* ``scaled``: ``tau = 1.5 w``, which keeps the band-to-bin ratio of the default.

The case ``w = 1`` with ``fixed`` is CIBICA with its defaults, so its
replicate-mean Jaccard values equal those of the study sweep.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from cibica.analysis.circle_geometry import jaccard_circles
from cibica.estimate import cibica_hypotheses, modal_bin, refine_circle
from cibica.io import load_image
from cibica.parallel import task_rng
from cibica.preprocessing import get_preprocessing_configs, preprocess_green_level
from cibica.study_config import BEST_GL, METHOD_ID, RMAX, RMIN

#: Consensus bin width and inlier band of CIBICA's defaults, in px.
BIN_WIDTH = 1.0
INLIER_BAND = 1.5

#: Bin widths of the check, in px.
WIDTHS: tuple[float, ...] = (0.5, 1.0, 2.0)
#: Rules for the inlier band.
RULES: tuple[str, ...] = ("fixed", "scaled")
#: Refined circles closer than this in x, y and r (px) count as the same.
SAME_TOL = 0.01

_FIELDS = ("j", "votes", "tied", "mx", "my", "mr", "x", "y", "r")


def tau_of(rule: str, width: float) -> float:
    """Inlier band of a tau rule at a bin width."""
    return INLIER_BAND if rule == "fixed" else INLIER_BAND * width


def _region(
    coord: np.ndarray,
    rng: np.random.Generator,
    widths: Sequence[float],
    xmax: int,
    ymax: int,
    truth: tuple[float, float, float],
    replicates: int,
    n_triplets: int,
) -> dict[tuple[float, str], dict[str, np.ndarray]]:
    """Every replicate of one region; per ``(w, rule)`` arrays over replicates."""
    keys = [(w, rule) for w in widths for rule in RULES]
    out = {k: {f: np.full(replicates, np.nan) for f in _FIELDS} for k in keys}
    for rep in range(replicates):
        if len(coord) < 3:
            for k in keys:
                out[k]["j"][rep] = 0.0
            continue
        cx, cy, rad = cibica_hypotheses(
            coord,
            n_triplets=n_triplets,
            xmax=xmax,
            ymax=ymax,
            rmin=RMIN,
            rmax=RMAX,
            rng=rng,
        )
        for w in widths:
            if len(rad) == 0:
                for rule in RULES:
                    out[(w, rule)]["j"][rep] = 0.0
                continue
            mode, votes, n_tied = modal_bin(cx, cy, rad, w)
            for rule in RULES:
                x, y, r = refine_circle(coord, mode, tau_of(rule, w))
                o = out[(w, rule)]
                o["votes"][rep], o["tied"][rep] = votes, n_tied > 1
                o["mx"][rep], o["my"][rep], o["mr"][rep] = mode[1], mode[0], mode[2]
                o["x"][rep], o["y"][rep], o["r"][rep] = x, y, r
                o["j"][rep] = (
                    jaccard_circles(*truth, x, y, r)
                    if not np.isnan(x) and r > 0
                    else 0.0
                )
    return out


def _nan_stat(fn, values: np.ndarray, valid: np.ndarray) -> float:
    return float(fn(values)) if valid.any() else np.nan


def run_bin_width(
    data_dir: str | Path,
    *,
    widths: Sequence[float] = WIDTHS,
    replicates: int = 100,
    seed: int = 42,
    n_triplets: int = 500,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Evaluate every bin width and tau rule on every region of the window.

    Args:
        data_dir: Dataset directory with ``Ground_Truth.csv`` and
            ``black_sphere_ROI/``.
        widths: Bin widths in px; 1 px is always added as the reference.
        replicates: Runs per region, as in the study sweep.
        seed: Base seed of the study sweep.
        n_triplets: Triplets per run.
        max_frames: Use only the first frames, for a quick test.

    Returns:
        pandas.DataFrame: One row per region, width and tau rule, aggregated
        over the replicates.
    """
    data = Path(data_dir)
    widths = sorted(set(widths) | {BIN_WIDTH})
    truth_table = pd.read_csv(data / "Ground_Truth.csv")
    configs = get_preprocessing_configs()
    cfg_index = {c["name"]: i for i, c in enumerate(configs)}
    rows = []
    for image_index, rec in truth_table.iterrows():
        if max_frames is not None and int(image_index) >= max_frames:
            break
        image = load_image(data / "black_sphere_ROI" / f"{rec['Filename']}.png")
        height, width = image.shape[:2]
        for gl in BEST_GL:
            config_index = cfg_index[gl]
            green = int(configs[config_index]["green_level"])
            _, _, coord = preprocess_green_level(image, green, edges="boundary")
            rng = task_rng(seed, int(image_index), config_index, METHOD_ID["CIBICA"])
            res = _region(
                coord,
                rng,
                widths,
                width,
                height,
                (rec["X"], rec["Y"], rec["R"]),
                replicates,
                n_triplets,
            )
            for rule in RULES:
                ref = res[(BIN_WIDTH, rule)]
                for w in widths:
                    o = res[(w, rule)]
                    same_mode = (
                        (np.abs(o["mx"] - ref["mx"]) <= w / 2)
                        & (np.abs(o["my"] - ref["my"]) <= w / 2)
                        & (np.abs(o["mr"] - ref["mr"]) <= w / 2)
                    )
                    same = (
                        (np.abs(o["x"] - ref["x"]) < SAME_TOL)
                        & (np.abs(o["y"] - ref["y"]) < SAME_TOL)
                        & (np.abs(o["r"] - ref["r"]) < SAME_TOL)
                    )
                    dc = np.hypot(o["x"] - ref["x"], o["y"] - ref["y"])
                    valid = ~np.isnan(o["votes"])
                    rows.append(
                        {
                            "Filename": rec["Filename"],
                            "frame": int(image_index),
                            "config": gl,
                            "n_edge": len(coord),
                            "w": w,
                            "tau_rule": rule,
                            "tau": tau_of(rule, w),
                            "replicates": replicates,
                            "n_valid": int(valid.sum()),
                            "jaccard_mean": float(np.mean(o["j"])),
                            "votes_median": _nan_stat(np.nanmedian, o["votes"], valid),
                            "votes_min": _nan_stat(np.nanmin, o["votes"], valid),
                            "votes_max": _nan_stat(np.nanmax, o["votes"], valid),
                            "n_votes_le2": int(np.sum(o["votes"] <= 2)),
                            "n_tied": int(np.nansum(o["tied"])),
                            "n_same_mode": int(same_mode.sum()),
                            "n_same_circle": int(same.sum()),
                            "dc_median": _nan_stat(np.nanmedian, dc, valid),
                            "dc_max": _nan_stat(np.nanmax, dc, valid),
                        }
                    )
    return pd.DataFrame(rows)


#: Largest ``|dJ|`` at which the 1 px run counts as the study's sweep.
REPRODUCTION_TOL = 1e-9
#: Status text of a failed reproduction check.
MISMATCH = "MISMATCH, the results below are not the study's algorithm"


def reproduction_check(df: pd.DataFrame, archived_csv: Path) -> str:
    """Largest difference between ``w = 1, fixed`` and an archived sweep table.

    Args:
        df: Output of :func:`run_bin_width` over all frames.
        archived_csv: ``Jaccard_CIBICA_<tag>.csv`` of the study sweep run with
            the same seed and replicates.

    Returns:
        str: One line stating the maximum absolute difference and ``OK`` when
        it is below :data:`REPRODUCTION_TOL`, else :data:`MISMATCH`.
    """
    arch = pd.read_csv(archived_csv, encoding="utf-8-sig").set_index("Filename")
    ref = df[(df.w == BIN_WIDTH) & (df.tau_rule == "fixed")]
    diff = np.array(
        [
            abs(row.jaccard_mean - arch.loc[row.Filename, row.config])
            for row in ref.itertuples()
        ]
    )
    status = "OK" if diff.max() < REPRODUCTION_TOL else MISMATCH
    return (
        f"Reproduction check, w = 1 px and tau = 1.5 px against "
        f"{archived_csv.name}: max |dJ| = {diff.max():.2e} over {len(diff)} "
        f"regions ({status})"
    )


def summarise_bin_width(df: pd.DataFrame) -> str:
    """Comparison of every width with ``w = 1`` for both tau rules, as text."""
    lines: list[str] = []
    widths = sorted(df.w.unique())
    for rule in RULES:
        sub = df[df.tau_rule == rule]
        ref_frame = sub[sub.w == BIN_WIDTH].groupby("frame").jaccard_mean.mean()
        n_reg = int((sub.w == BIN_WIDTH).sum())
        band = "tau = 1.5 px for every w" if rule == "fixed" else "tau = 1.5 w"
        lines += [
            "",
            f"tau rule '{rule}' ({band}); {n_reg} regions x "
            f"{int(sub.replicates.iloc[0])} replicates, {ref_frame.size} frames",
            f"{'w/px':>5} {'tau':>5} {'votes med [min-max]':>20} {'<=2':>6} "
            f"{'tied':>6} {'same mode':>15} {'same circle':>15} "
            f"{'|dc| med/max px':>16} {'J mean (sd)':>15} {'dJ median':>10} "
            f"{'p (Wilcoxon)':>12} {'r_rb':>6}",
        ]
        for w in widths:
            c = sub[sub.w == w]
            n = int(c.n_valid.sum())
            frame = c.groupby("frame").jaccard_mean.mean()
            d = (frame - ref_frame).to_numpy()
            nz = d[d != 0]
            if w == BIN_WIDTH or nz.size == 0:
                p_txt, rrb_txt = "-", "-"
            else:
                p_txt = f"{wilcoxon(nz).pvalue:.3g}"
                ranks = rankdata(np.abs(nz))
                rrb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
                rrb_txt = f"{rrb:.2f}"
            votes = (
                f"{c.votes_median.median():.0f} "
                f"[{c.votes_min.min():.0f}-{c.votes_max.max():.0f}]"
            )
            same_mode = int(c.n_same_mode.sum())
            same_circle = int(c.n_same_circle.sum())
            lines.append(
                f"{w:>5g} {tau_of(rule, w):>5g} {votes:>20} "
                f"{int(c.n_votes_le2.sum()):>6} {int(c.n_tied.sum()):>6} "
                f"{f'{same_mode}/{n} ({same_mode / n:.1%})':>15} "
                f"{f'{same_circle}/{n} ({same_circle / n:.1%})':>15} "
                f"{f'{c.dc_median.median():.3f}/{c.dc_max.max():.2f}':>16} "
                f"{f'{frame.mean():.4f} ({frame.std():.4f})':>15} "
                f"{np.median(d):>10.4f} {p_txt:>12} {rrb_txt:>6}"
            )
    lines += [
        "",
        "Columns: votes = hypotheses in the modal bin (median over regions of "
        "the per-region median over replicates, and the extremes over all "
        "estimates); <=2 = estimates whose modal bin holds at most two "
        "hypotheses; tied = estimates with more than one modal bin (resolved to "
        "the smallest (r, x, y) as in the package); same mode = estimates whose "
        "modal bin centre at w is within w / 2 of the w = 1 modal bin centre in "
        "x, y and r, limits included, same replicate (for w > 1 a w = 1 centre "
        "on the border of two bins counts for either, for w < 1 only the bin "
        "centred on it counts, so the shares are not comparable across w); "
        f"same circle = estimates whose refined x, y and r are within {SAME_TOL} "
        "px of w = 1, same replicate; |dc| = distance between refined centres "
        "and w = 1 (median over regions of the per-region median, and the "
        "maximum); J = Jaccard index with the ground truth, averaged over "
        "replicates and the reference window per frame; dJ, p and r_rb compare "
        "these frame means with w = 1 (paired Wilcoxon signed-rank, two-sided, "
        "zero differences dropped; r_rb = matched-pairs rank-biserial "
        "correlation, positive when w scores higher).",
    ]
    return "\n".join(lines) + "\n"
