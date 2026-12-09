"""Independent references for the inflow-quality indicator tests.

Each reference is written with plain Python loops and imports nothing from
``novomodelo_bridge``, so a test that compares a kernel to it cannot pass by
sharing a bug with the kernel.
"""

from __future__ import annotations

import math

import numpy as np


def weighted_moments_reference(
    x: np.ndarray, w: np.ndarray
) -> tuple[float, float, float, float]:
    """``(mean, std, skewness, negative_fraction)`` of *x* under weights *w*.

    ``NaN`` entries of *x* are dropped and *w* is renormalised over the rest.
    The divisor is the weight sum, never N-1, and the skewness is g1 without
    bias correction. A sample with no observation returns four ``NaN``; one
    with zero variance returns a ``NaN`` skewness.
    """
    observations = [
        (float(value), float(weight))
        for value, weight in zip(x, w, strict=True)
        if not math.isnan(value)
    ]
    total = 0.0
    for _, weight in observations:
        total += weight
    if total <= 0.0:
        return math.nan, math.nan, math.nan, math.nan
    mean = 0.0
    negative_fraction = 0.0
    for value, weight in observations:
        mean += weight / total * value
        if value < 0.0:
            negative_fraction += weight / total
    variance = 0.0
    third = 0.0
    for value, weight in observations:
        variance += weight / total * (value - mean) ** 2
        third += weight / total * (value - mean) ** 3
    skewness = third / variance**1.5 if variance > 0.0 else math.nan
    return mean, math.sqrt(variance), skewness, negative_fraction


def periodic_acf_reference(
    values: np.ndarray,
    season_ids: np.ndarray,
    weights: np.ndarray,
    cycle_length: int,
    max_lag: int,
    compare_start: int = 0,
) -> dict[tuple[int, int], tuple[float, int]]:
    """``{(season, lag): (autocorrelation, pairs)}`` for one entity.

    *values* has shape ``(trajectory, occurrence)``. A pair is ``(x[c, t],
    x[c, t - lag])`` of one trajectory with ``season_ids[t] == season``,
    ``t >= compare_start``, ``t - lag >= 0`` and neither member ``NaN``; the
    lagged member may precede ``compare_start``. Pair weights are the
    trajectory weights renormalised over the pairs. Mean and std of a season
    are taken over its occurrences from ``compare_start`` on, the partner's
    from season ``(season - lag) % cycle_length``.

    The autocorrelation is ``NaN`` when either std is within
    ``1e-12 * max(1, |mean|)`` of zero or has no weighted observation, or when
    fewer than 2 pairs carry weight.
    """
    n_trajectories, n_occurrences = values.shape
    moments: dict[int, tuple[float, float]] = {}
    for season in range(cycle_length):
        cells: list[float] = []
        cell_weights: list[float] = []
        for c in range(n_trajectories):
            for t in range(n_occurrences):
                if t >= compare_start and season_ids[t] == season:
                    cells.append(float(values[c, t]))
                    cell_weights.append(float(weights[c]))
        mean, std, _, _ = weighted_moments_reference(
            np.array(cells), np.array(cell_weights)
        )
        moments[season] = (mean, std)

    def degenerate(season: int) -> bool:
        mean, std = moments[season]
        return math.isnan(mean) or std <= 1e-12 * max(1.0, abs(mean))

    result: dict[tuple[int, int], tuple[float, int]] = {}
    for season in range(cycle_length):
        for lag in range(1, max_lag + 1):
            partner = (season - lag) % cycle_length
            pairs: list[tuple[float, float, float]] = []
            for c in range(n_trajectories):
                for t in range(n_occurrences):
                    if t < compare_start or t - lag < 0 or season_ids[t] != season:
                        continue
                    current, lagged = float(values[c, t]), float(values[c, t - lag])
                    if not (math.isnan(current) or math.isnan(lagged)):
                        pairs.append((current, lagged, float(weights[c])))
            total = 0.0
            for _, _, weight in pairs:
                total += weight
            if (
                degenerate(season)
                or degenerate(partner)
                or len(pairs) < 2
                or total <= 0
            ):
                result[season, lag] = (math.nan, len(pairs))
                continue
            covariance = 0.0
            for current, lagged, weight in pairs:
                covariance += (
                    weight
                    / total
                    * (current - moments[season][0])
                    * (lagged - moments[partner][0])
                )
            result[season, lag] = (
                covariance / (moments[season][1] * moments[partner][1]),
                len(pairs),
            )
    return result


def weighted_pearson_reference(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted Pearson correlation of *x* and *y* under weights *w*.

    A cell with a ``NaN`` in either series is dropped and *w* is renormalised
    over the rest. Mean and std of each series are taken over the remaining
    cells, with the weight sum as divisor. The result is ``NaN`` when fewer
    than 3 cells remain, when they carry no weight, or when either std is
    within ``1e-12 * max(1, |mean|)`` of zero.
    """
    cells = [
        (float(a), float(b), float(c))
        for a, b, c in zip(x, y, w, strict=True)
        if not (math.isnan(a) or math.isnan(b))
    ]
    if len(cells) < 3:
        return math.nan
    xs = np.array([a for a, _, _ in cells])
    ys = np.array([b for _, b, _ in cells])
    ws = np.array([c for _, _, c in cells])
    mean_x, std_x, _, _ = weighted_moments_reference(xs, ws)
    mean_y, std_y, _, _ = weighted_moments_reference(ys, ws)
    total = 0.0
    for _, _, weight in cells:
        total += weight
    if (
        total <= 0.0
        or std_x <= 1e-12 * max(1.0, abs(mean_x))
        or std_y <= 1e-12 * max(1.0, abs(mean_y))
    ):
        return math.nan
    covariance = 0.0
    for a, b, weight in cells:
        covariance += weight / total * (a - mean_x) * (b - mean_y)
    return covariance / (std_x * std_y)
