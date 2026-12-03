# Copyright 2026 Esteban Román Catafau and Torbjörn E. M. Nordling
# SPDX-License-Identifier: Apache-2.0
"""
CIBICA: circle fitting using triplet combinations with a joint-mode consensus

Circles are fitted through sampled triplets of edge points, the most frequent
``(r, x, y)`` bin (whole-pixel rounding by default) is taken as the consensus,
and the consensus is refined by least squares on its inlier edge points
(:func:`joint_mode_3d`, :func:`modal_bin`).
:func:`median_3d` is a deprecated alias kept for existing callers.
"""

import warnings
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from cibica._rng import resolve_rng
from cibica._sentinel import NO_CIRCLE

_ENUM_THRESHOLD = 20_000


def sample_triplets(n_points, n_triplets, rng=None):
    """Draw distinct unordered index triplets uniformly from ``C(n_points, 3)``.

    Args:
        n_points: Number of points to choose from.
        n_triplets: Number of distinct triplets wanted.  Silently clamped to
            ``C(n_points, 3)`` when fewer combinations exist.
        rng: Generator, seed, or ``None`` (see :func:`cibica._rng.resolve_rng`).

    Returns:
        numpy.ndarray: Array of shape ``(k, 3)`` with ``k <= n_triplets``, each
        row strictly increasing.

    Sampling is uniform without replacement.
    """
    rng = resolve_rng(rng)
    total = n_points * (n_points - 1) * (n_points - 2) // 6
    k = min(n_triplets, total)
    if k <= 0:
        return np.empty((0, 3), dtype=np.int64)

    if total <= _ENUM_THRESHOLD:
        combi = np.array(list(combinations(range(n_points), 3)), dtype=np.int64)
        return combi[rng.choice(total, size=k, replace=False)]

    seen = set()
    out = np.empty((k, 3), dtype=np.int64)
    filled = 0
    while filled < k:
        batch = rng.integers(0, n_points, size=(2 * (k - filled) + 16, 3))
        batch.sort(axis=1)
        batch = batch[(batch[:, 0] < batch[:, 1]) & (batch[:, 1] < batch[:, 2])]
        for row in batch:
            key = (int(row[0]), int(row[1]), int(row[2]))
            if key not in seen:
                seen.add(key)
                out[filled] = row
                filled += 1
                if filled == k:
                    break
    return out


_COLLINEAR_TOL = 1e-10


def vectorized_XYR(
    p1,
    p2,
    p3,
    xmax=50,
    ymax=50,
    rmin=4,
    rmax=30,
    minval=-np.inf,
    margin=np.inf,
    collinear_tol=_COLLINEAR_TOL,
):
    """
    Vectorized circle fitting through triplets of points.

    This is the core CIBICA function that fits circles through multiple
    triplets simultaneously and filters invalid results using the same
    three criteria as 3C-FBI:
      Filter 1 — Collinearity:  discard if |det| <= collinear_tol.
                Default 1e-10, the cutoff RHT uses for the same test. A
                triplet collinear to within floating-point rounding divides
                by a near-zero determinant and yields a huge radius, so it is
                rejected here rather than left to Filter 3.
      Filter 2 — Center bounds: discard if the rounded center lies outside
                [minval, xmax+margin-1] x [minval, ymax+margin-1].
                Off by default (minval = -inf, margin = inf); Filter 3's rmax
                already confines a center to within rmax of one of the
                triplet's edge points. Pass minval and margin to bound it.
      Filter 3 — Radius range:  discard if r < rmin or r > rmax.
                Defaults: rmin = 4, rmax = 30 (px), tuned for the
                real-world Exp A sphere radii. Override for synthetic
                experiments (e.g. B1 r=100, B2 r=120).

    Parameters
    ----------
    p1, p2, p3 : numpy.ndarray
        Arrays of points, shape (N, 2) where N is number of triplets
    xmax, ymax : int
        Maximum image dimensions for filtering
    rmin, rmax : float, optional
        Minimum and maximum allowed radius (default: 4, 30 px).
    minval : float, optional
        Minimum allowed center coordinate (default: -inf, i.e. no bound).
    collinear_tol : float, optional
        Determinant magnitude at or below which a triplet is treated as
        collinear (default: 1e-10).
    margin : float, optional
        Slack added above xmax/ymax for the centre bound (default: inf,
        i.e. no bound).

    Returns
    -------
    cx, cy, radius : numpy.ndarray
        Arrays of circle centers and radii after filtering
    """
    temp = p2[:, 0] * p2[:, 0] + p2[:, 1] * p2[:, 1]
    bc = (p1[:, 0] * p1[:, 0] + p1[:, 1] * p1[:, 1] - temp) / 2
    cd = (temp - p3[:, 0] * p3[:, 0] - p3[:, 1] * p3[:, 1]) / 2
    det = (p1[:, 0] - p2[:, 0]) * (p2[:, 1] - p3[:, 1]) - (p2[:, 0] - p3[:, 0]) * (
        p1[:, 1] - p2[:, 1]
    )

    # Filter 1 — Collinearity: discard if |det| <= collinear_tol
    zeros = np.where(np.abs(det) <= collinear_tol)
    p1 = np.delete(p1, zeros, 0)
    p2 = np.delete(p2, zeros, 0)
    p3 = np.delete(p3, zeros, 0)
    bc = np.delete(bc, zeros, 0)
    cd = np.delete(cd, zeros, 0)
    det = np.delete(det, zeros, 0)

    cx = (bc * (p2[:, 1] - p3[:, 1]) - cd * (p1[:, 1] - p2[:, 1])) / det
    cy = ((p1[:, 0] - p2[:, 0]) * cd - (p2[:, 0] - p3[:, 0]) * bc) / det

    # Filter 2 — Center bounds, off by default. The test uses the rounded
    # centre so that a bound admits exactly the centres joint_mode_3d compares.
    cx_enc = np.round(cx)
    cy_enc = np.round(cy)
    deletes = np.where(
        (cx_enc < minval)
        | (cy_enc < minval)
        | (cx_enc > xmax + margin - 1)
        | (cy_enc > ymax + margin - 1)
    )
    cx = np.delete(cx, deletes, 0)
    cy = np.delete(cy, deletes, 0)
    p1 = np.delete(p1, deletes, 0)

    # Filter 3 — Radius range: discard if r < rmin or r > rmax
    radius = np.sqrt((cx - p1[:, 0]) ** 2 + (cy - p1[:, 1]) ** 2)

    big_radius = np.where(radius > rmax)
    radius = np.delete(radius, big_radius, 0)
    cx = np.delete(cx, big_radius, 0)
    cy = np.delete(cy, big_radius, 0)

    small_radius = np.where(radius < rmin)
    radius = np.delete(radius, small_radius, 0)
    cx = np.delete(cx, small_radius, 0)
    cy = np.delete(cy, small_radius, 0)

    return cx, cy, radius


#: Width in px of the consensus bins: whole-pixel rounding.
BIN_WIDTH = 1.0

#: Half-width in px of the band around the consensus circle whose edge points
#: enter the least-squares refinement.
INLIER_BAND = 1.5


def modal_bin(x, y, r, bin_width=BIN_WIDTH):
    """
    Most populated ``(r, x, y)`` bin, with its vote count and the number of ties.

    Each hypothesis is assigned to the bin whose centre, a multiple of
    ``bin_width`` in each parameter, is nearest. ``bin_width = 1`` is the
    whole-pixel rounding of :func:`joint_mode_3d`.
    A value exactly halfway between two bin centres goes to the bin with the
    even index (NumPy's round-half-to-even), so at ``bin_width = 1`` a centre
    coordinate of 20.5 is counted in bin 20 and one of 21.5 in bin 22. Circles
    through whole-pixel edge points have such half-integer centres in roughly
    one hypothesis in eight, so even-indexed bins collect slightly more votes
    than odd-indexed ones. The rule is that of 3.0.0 and is kept so that the
    default reproduces its results.
    Ties resolve to the lexicographically smallest ``(r, x, y)`` bin.

    Parameters
    ----------
    x, y, r : numpy.ndarray
        Arrays of circle parameters
    bin_width : float, optional
        Bin width in px (default: 1).

    Returns
    -------
    mode : tuple of float
        Bin centre ``(x, y, r)``.
    votes : int
        Hypotheses in the modal bin.
    n_tied : int
        Bins holding as many hypotheses as the modal bin, itself included.

    Raises
    ------
    ValueError
        If ``bin_width`` is not positive.
    """
    if not bin_width > 0:
        raise ValueError(f"bin_width must be positive, got {bin_width}")
    cells = np.round(np.c_[r, x, y] / bin_width, 0) * bin_width
    rows, counts = np.unique(cells, axis=0, return_counts=True)
    best = int(np.argmax(counts))
    r_out, x_out, y_out = rows[best]
    n_tied = int(np.sum(counts == counts[best]))
    return (float(x_out), float(y_out), float(r_out)), int(counts[best]), n_tied


def joint_mode_3d(x, y, r, bin_width=BIN_WIDTH):
    """
    Joint mode of the circle parameters (x, y, r).

    Takes the most frequent binned ``(r, x, y)`` triple; with the default
    ``bin_width = 1`` this is the most frequent rounded triple.
    Ties resolve to the lexicographically smallest triple.

    Parameters
    ----------
    x, y, r : numpy.ndarray
        Arrays of circle parameters
    bin_width : float, optional
        Bin width in px (default: 1); see :func:`modal_bin`.

    Returns
    -------
    x_out, y_out, r_out : float
        Parameters of the most frequent binned circle
    """
    mode, _votes, _n_tied = modal_bin(x, y, r, bin_width)
    return mode


def median_3d(x, y, r, xmax=100, ymax=100):
    """
    Deprecated alias of :func:`joint_mode_3d`; the result is a mode.

    ``xmax`` and ``ymax`` are ignored. The alias will be removed in the next
    major release.
    """
    warnings.warn(
        "median_3d returns a joint mode, not a median; use joint_mode_3d",
        DeprecationWarning,
        stacklevel=2,
    )
    return joint_mode_3d(x, y, r)


def LS_circle(x, y):
    """
    Least squares circle fitting.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates of points on the circle

    Returns
    -------
    xc, yc : float
        Circle center coordinates
    r : float
        Circle radius
    residu : float
        Sum of squared residuals
    """
    A = np.ones((len(x), 3))
    A[:, 0] = 2 * x
    A[:, 1] = 2 * y
    b = x**2 + y**2
    X = np.matmul(np.linalg.inv(np.matmul(A.T, A)), np.matmul(A.T, b))
    xc, yc = X[0], X[1]
    r = np.sqrt(X[2] + xc**2 + yc**2)
    residu = np.sum((np.sqrt((x - xc) ** 2 + (y - yc) ** 2) - r) ** 2)
    return xc, yc, r, residu


def refine_circle(coord, mode, inlier_band=INLIER_BAND):
    """
    Least-squares refinement of a consensus circle on its inlier edge points.

    Parameters
    ----------
    coord : numpy.ndarray
        Edge point coordinates, shape (N, 2) as [[row,col], ...]
    mode : tuple of float
        Consensus circle ``(row, col, r)``, as :func:`joint_mode_3d` returns it.
    inlier_band : float, optional
        Edge points whose distance to the consensus circle is below this many
        px are fitted (default: 1.5).

    Returns
    -------
    x, y, r : float
        Refined circle in image convention (column, row, radius), rounded to
        three decimals; the consensus circle itself when fewer than three
        edge points lie in the band.
    """
    near = np.where(np.abs(cdist([(mode[0], mode[1])], coord) - mode[2]) < inlier_band)
    circle_points = coord[near[1]]
    if len(circle_points) >= 3:
        xl, yl, rl, _res = np.round(
            LS_circle(circle_points[:, 0], circle_points[:, 1]), 3
        )
        return yl, xl, rl  # Return as x, y, r
    return mode[1], mode[0], mode[2]  # Return as x, y, r


def CIBICA(
    coord,
    n_triplets=500,
    xmax=50,
    ymax=50,
    refinement=True,
    rmin=4,
    rmax=30,
    minval=-np.inf,
    margin=np.inf,
    rng=None,
    bin_width=BIN_WIDTH,
    inlier_band=INLIER_BAND,
):
    """
    Circle detection using CIBICA method.

    Main function that implements the complete CIBICA algorithm:
    1. Sample random triplets of edge points
    2. Fit circles through each triplet and discard those outside the radius
       bounds
    3. Take the most frequent (r, x, y) bin as the consensus; the default
       1 px bins are whole-pixel rounding
    4. Optionally refine by least squares on the edge points within
       ``inlier_band`` px of the consensus circle (default: 1.5 px)

    Parameters
    ----------
    coord : numpy.ndarray
        Edge point coordinates, shape (N, 2) as [[row,col], [row,col], ...]
    n_triplets : int
        Number of random triplets to sample (default: 500)
    xmax, ymax : int
        Image dimensions for filtering (default: 50, 50)
    refinement : bool
        Whether to apply least squares refinement (default: True)
    rmin, rmax : float, optional
        Allowed radius range (default: 4, 30 px — original CIBICA values).
        Override for synthetic experiments where r0 falls outside this range.
    minval : float, optional
        Lower bound on center coordinate (default: -inf, i.e. no bound).
    margin : float, optional
        Slack added above xmax/ymax for the centre bound (default: inf,
        i.e. no bound). Finite ``minval`` and ``margin`` confine centres
        to the image rectangle; see vectorized_XYR.
    rng : numpy.random.Generator, int, or None, optional
        Source of randomness for triplet sampling. Pass an explicit generator
        when calling from worker processes so results do not depend on
        scheduling order; ``None`` derives one from the global NumPy stream.
    bin_width : float, optional
        Width in px of the consensus bins in r, x and y (default: 1, the
        whole-pixel rounding of the study); see :func:`modal_bin`.
    inlier_band : float, optional
        Edge points whose distance to the consensus circle is below this many
        px enter the least-squares refinement (default: 1.5).

    Returns
    -------
    x, y, r : float
        Circle center (x, y) and radius r

    Examples
    --------
    >>> from cibica.preprocessing import preprocess_green_level
    >>> _, _, edgels = preprocess_green_level(image, green_level=72)
    >>> x, y, r = CIBICA(edgels, n_triplets=10000)
    """
    if not inlier_band > 0:
        raise ValueError(f"inlier_band must be positive, got {inlier_band}")
    if len(coord) < 3:
        return NO_CIRCLE

    # Sample triplets without enumerating C(n, 3); see sample_triplets.
    RandomSample = sample_triplets(len(coord), n_triplets, rng)

    # Get triplet coordinates
    p1 = coord[RandomSample[:, 0]]
    p2 = coord[RandomSample[:, 1]]
    p3 = coord[RandomSample[:, 2]]

    # Fit circles
    cx, cy, radius = vectorized_XYR(
        p1, p2, p3, xmax, ymax, rmin=rmin, rmax=rmax, minval=minval, margin=margin
    )

    # Joint-mode consensus
    XYR = joint_mode_3d(cx, cy, radius, bin_width=bin_width)

    if not refinement:
        return XYR[1], XYR[0], XYR[2]  # Return as x, y, r

    return refine_circle(coord, XYR, inlier_band)
