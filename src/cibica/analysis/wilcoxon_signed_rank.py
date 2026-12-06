# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""Wilcoxon signed-rank test reporting both sidedness conventions.

The manuscript declares the focal CIBICA-versus-baseline test two-sided,
matching the ``wilcoxon(..., alternative="two-sided")`` the experiment calls.
This function returns both conventions, together with the ``W+`` statistic the
manuscript quotes, so a reader can check either without re-running anything.

Two conventions are made explicit here:

``W+`` versus SciPy's statistic
    Under ``alternative="two-sided"`` SciPy returns ``min(W+, W-)``; the
    manuscript quotes ``W+``. ``W+`` is taken from the one-sided fit.
Sign of the rank-biserial correlation
    Feeding ``min(W+, W-)`` to the rank-biserial formula makes the correlation
    negative for an improvement, and the manuscript reports the absolute value.
    Computing it from ``W+`` gives the same magnitude with the sign matching
    the direction of the effect.

References:
    Kerby, D. S. (2014). The simple difference formula: An approach to teaching
        nonparametric correlation. *Comprehensive Psychology*, 3, Article 1.
        https://doi.org/10.2466/11.IT.3.1
"""

from __future__ import annotations

import warnings

import numpy as np

#: Largest number of pairs for which SciPy's ``method="auto"`` can choose the
#: exact null distribution; above it the normal approximation is always used.
_EXACT_MAX_PAIRS = 50


def _likely_scipy_method(x, y) -> str:
    """The method SciPy 1.18's ``method="auto"`` chooses for these samples.

    More than 50 pairs: the normal approximation. Otherwise the exact test
    when no difference is zero and no two absolute differences are equal, a
    permutation test up to 13 pairs, and the normal approximation above.
    """
    # Subtract in the inputs' own dtype, as SciPy does: float32 differences
    # can tie or vanish where their float64 values would not.
    d = np.asarray(x) - np.asarray(y)
    if d.size > _EXACT_MAX_PAIRS:
        return "asymptotic"
    nonzero = np.abs(d[d != 0])
    if nonzero.size == d.size and np.unique(nonzero).size == nonzero.size:
        return "exact"
    return "permutation" if d.size <= 13 else "asymptotic"


def scipy_wilcoxon_method(x, y, alternative: str, p_auto: float) -> str:
    """Name the method SciPy's ``wilcoxon(method="auto")`` used for ``p_auto``.

    SciPy picks the exact null distribution, a permutation test or the normal
    approximation from the data (zero and tied differences, and the sample
    size), with a rule that has changed between versions. Rather than rely on
    the rule, the p-value is recomputed with each explicit method and the one
    that reproduces it is named. Two methods can give the same p-value, for
    example p = 1, so the method SciPy 1.18's rule picks is tried first (see
    :func:`_likely_scipy_method`). This also spares the exact and permutation
    tests, which take about a second each on thousands of pairs.

    One part of the rule is applied directly: above 50 pairs SciPy never uses
    the exact distribution, so it is not tried there. Trying it would cost
    cubic time and quadratic memory in the sample size (minutes and gigabytes
    for the thousands of regions of the second-circle experiment), and where
    both p-values underflow to zero it would be named in place of the normal
    approximation that was used.

    Args:
        x: First sample.
        y: Second sample, paired with ``x``.
        alternative: The ``alternative`` of the call that gave ``p_auto``.
        p_auto: The p-value of that call.

    Returns:
        str: ``"exact"``, ``"asymptotic"`` (the normal approximation),
        ``"permutation"`` or ``"unknown"`` when none reproduces ``p_auto``.
    """
    from scipy.stats import PermutationMethod, wilcoxon

    methods: dict[str, object] = {
        "asymptotic": "asymptotic",
        "exact": "exact",
        "permutation": PermutationMethod(),
    }
    if np.size(x) > _EXACT_MAX_PAIRS:
        del methods["exact"]
    first = _likely_scipy_method(x, y)
    for name in (first, *(m for m in methods if m != first)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = wilcoxon(x, y, alternative=alternative, method=methods[name])
        except (ValueError, TypeError):
            continue
        if p.pvalue == p_auto:
            return name
    return "unknown"


def wilcoxon_signed_rank(focal, baseline) -> dict:
    """Paired Wilcoxon signed-rank test, one- and two-sided.

    Args:
        focal: Per-frame scores for the focal method.
        baseline: Per-frame scores for the baseline, same frame order.

    Returns:
        dict: ``w_plus`` (sum of positive-difference ranks), ``w_minus``,
        ``w_statistic`` (SciPy's two-sided ``min(W+, W-)``), ``p_two_sided``,
        ``p_one_sided`` (alternative: focal > baseline), ``p_method`` (the
        method SciPy used for ``p_two_sided``, see
        :func:`scipy_wilcoxon_method`), ``rank_biserial``, ``n_pairs``,
        ``n_better``, ``n_worse`` and ``n_tied``.

    Raises:
        ValueError: If the inputs differ in length or every difference is zero.

    Notes:
        SciPy's default ``zero_method="wilcox"`` discards zero differences
        before ranking, so ``w_minus`` and the rank-biserial correlation are
        taken over the rank total of the untied pairs, ``m(m + 1)/2`` with
        ``m = n_better + n_worse``. ``n_tied`` reports how many pairs were
        discarded.
    """
    from scipy.stats import wilcoxon

    focal = np.asarray(focal, float)
    baseline = np.asarray(baseline, float)
    if focal.shape != baseline.shape:
        raise ValueError("focal and baseline must cover the same frames")
    diff = focal - baseline
    if np.all(diff == 0):
        raise ValueError("all paired differences are zero; the test is undefined")

    n = int(diff.size)
    untied = int(np.count_nonzero(diff))
    two = wilcoxon(focal, baseline, alternative="two-sided")
    greater = wilcoxon(focal, baseline, alternative="greater")
    w_plus = float(greater.statistic)
    total = untied * (untied + 1) / 2
    return {
        "n_pairs": n,
        "w_plus": w_plus,
        "w_minus": total - w_plus,
        "w_statistic": float(two.statistic),
        "p_two_sided": float(two.pvalue),
        "p_one_sided": float(greater.pvalue),
        "p_method": scipy_wilcoxon_method(
            focal, baseline, "two-sided", float(two.pvalue)
        ),
        "rank_biserial": 2 * w_plus / total - 1,
        "n_better": int(np.sum(diff > 0)),
        "n_worse": int(np.sum(diff < 0)),
        "n_tied": int(np.sum(diff == 0)),
    }
