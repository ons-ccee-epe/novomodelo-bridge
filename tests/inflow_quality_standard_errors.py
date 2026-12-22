"""Standard errors and the joint criterion for the seeded inflow-indicator tests.

A failing seeded statistical test is triaged with the full z table and a second
independent seed, never reseeded to pass; a seed change carries its rationale
next to SEED.

The standard errors live in the tests only: the indicators file has no column
for them. :func:`cluster_standard_errors` uses an influence function per
trajectory, because the occurrences of one trajectory are dependent and the
trajectories are independent; the Bartlett and Fisher formulas assume
independent observations and are not used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

SEED = 20261209

_INDICATORS = ("mean", "std", "autocorrelation", "spatial_correlation")
_Moments = tuple[np.ndarray, np.ndarray]


def cluster_standard_errors(
    values: npt.ArrayLike,
    season_ids: npt.ArrayLike,
    weights: npt.ArrayLike,
    cycle_length: int,
    indicator: str,
    lag: int | None = None,
    peer: npt.ArrayLike | None = None,
    context: npt.ArrayLike | None = None,
) -> np.ndarray:
    """The standard error of *indicator* for each season, shape ``(cycle_length,)``.

    *values* is one entity's compared occurrences, shape ``(trajectory,
    occurrence)`` and without NaN; *season_ids* gives the season of each
    occurrence and *weights* the trajectory weights, divided by their sum. Every
    trajectory holds the same number of occurrences of a season, so the
    influence of trajectory ``c`` is the mean of ``ψ`` over its occurrences,
    ``ψ̄_c``, and ``SE² = Σ_c (w_c ψ̄_c)²``.

    - ``mean``: ``ψ = x − μ̂``.
    - ``std``: ``ψ = ((x − μ̂)² − v̂) / (2 ŝ)``, divisor N like the kernel.
    - ``spatial_correlation``: *peer* is the other entity's occurrences, same
      shape.
    - ``autocorrelation``: *lag* is required. The pair of an occurrence is the
      occurrence *lag* earlier of the same trajectory, taken from *context*
      (shape ``(trajectory, k)``, the occurrences just before *values*) when it
      precedes *values*; an occurrence with no earlier partner is not paired.

    A correlation is ``ρ̂ = mean(z_a z_b)`` over the pairs, each ``z`` standardised
    by the mean and std of its own season over *values*, the partner's season
    being ``(season − lag) % cycle_length``. Its influence is ``ψ̄_c =
    mean_c(z_a z_b) − ρ̂ (mean_c(z_a²) + mean_c(z_b²)) / 2``, the two means of
    ``z²`` taken over the compared occurrences of the two seasons, the cells
    their stds are estimated on. They are the cells of the pairs, and ``ψ`` the
    usual ``z_a z_b − ρ̂ (z_a² + z_b²) / 2``, except where the partner of an
    occurrence lies in *context* or is not paired: there the std of the
    partner is estimated on other cells than the pair uses, and taking the
    pair's ``z_b²`` instead understates the standard error by up to a half.

    A season with no pair has a NaN standard error.

    Raises:
        ValueError: *indicator* unknown, or *lag* or *peer* missing for the
            indicator that needs it.
    """
    if indicator not in _INDICATORS:
        raise ValueError(f"indicator must be one of {_INDICATORS}, got {indicator!r}")
    x = np.asarray(values, dtype=np.float64)
    seasons = np.asarray(season_ids)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    own = _season_moments(x, seasons, w, cycle_length)
    series, partner_moments, shift = x, own, 0
    if indicator == "spatial_correlation":
        if peer is None:
            raise ValueError("spatial_correlation needs a peer")
        series = np.asarray(peer, dtype=np.float64)
        partner_moments = _season_moments(series, seasons, w, cycle_length)
    elif indicator == "autocorrelation":
        if lag is None or lag < 1:
            raise ValueError("autocorrelation needs a lag of at least 1")
        shift = lag
        if context is not None:
            series = np.concatenate([np.asarray(context, dtype=np.float64), x], axis=1)
    offset = series.shape[1] - x.shape[1]
    errors = np.full(cycle_length, np.nan)
    for season in range(cycle_length):
        at = np.flatnonzero(seasons == season)
        if indicator in ("mean", "std"):
            influence = _moment_influence(x[:, at], w, indicator).mean(axis=1)
        else:
            partner = (season - shift) % cycle_length
            paired = at[at + offset >= shift]
            if not paired.size:
                continue
            partner_at = np.flatnonzero(seasons == partner)
            z_a = _standardised(x[:, paired], own, season)
            z_b = _standardised(
                series[:, offset + paired - shift], partner_moments, partner
            )
            rho = (w * (z_a * z_b).mean(axis=1)).sum()
            z_own = _standardised(x[:, at], own, season)
            z_partner = _standardised(
                series[:, offset:][:, partner_at], partner_moments, partner
            )
            influence = (z_a * z_b).mean(axis=1) - rho * (
                (z_own**2).mean(axis=1) + (z_partner**2).mean(axis=1)
            ) / 2
        errors[season] = math.sqrt(((w * influence) ** 2).sum())
    return errors


def _season_moments(
    values: np.ndarray, seasons: np.ndarray, weights: np.ndarray, cycle_length: int
) -> _Moments:
    """Weighted mean and std, divisor N, of each season's occurrences."""
    mean = np.full(cycle_length, np.nan)
    std = np.full(cycle_length, np.nan)
    for season in range(cycle_length):
        cells = values[:, seasons == season]
        if cells.shape[1]:
            mean[season] = (weights * cells.mean(axis=1)).sum()
            std[season] = math.sqrt(
                (weights * ((cells - mean[season]) ** 2).mean(axis=1)).sum()
            )
    return mean, std


def _standardised(cells: np.ndarray, moments: _Moments, season: int) -> np.ndarray:
    return (cells - moments[0][season]) / moments[1][season]


def _moment_influence(
    cells: np.ndarray, weights: np.ndarray, indicator: str
) -> np.ndarray:
    mean = (weights * cells.mean(axis=1)).sum()
    if indicator == "mean":
        return cells - mean
    variance = (weights * ((cells - mean) ** 2).mean(axis=1)).sum()
    return ((cells - mean) ** 2 - variance) / (2 * math.sqrt(variance))


def assert_within_standard_errors(
    z_by_cell: Mapping[str, float],
    *,
    per_cell: float = 3.0,
    max_exceedances: int = 3,
    hard_cap: float = 4.50,
) -> None:
    """Fail unless the cells agree with the model within standard errors.

    *z_by_cell* maps a label to ``z = (synthetic − model) / SE``; the label is
    printed as is, so it should name the indicator, entity and season and carry
    the synthetic value, the model value and the SE. The check fails when any
    ``|z|`` is above *hard_cap* (Bonferroni for about 144 cells) or when more
    than *max_exceedances* cells are above *per_cell*. A z that is not finite is
    above both. The ``AssertionError`` lists every cell by decreasing ``|z|``.
    """
    magnitude = {
        label: abs(z) if math.isfinite(z) else math.inf
        for label, z in z_by_cell.items()
    }
    ranked = sorted(magnitude, key=magnitude.__getitem__, reverse=True)
    exceeding = sum(magnitude[label] > per_cell for label in ranked)
    largest = magnitude[ranked[0]] if ranked else 0.0
    if largest <= hard_cap and exceeding <= max_exceedances:
        return
    table = "\n".join(f"{z_by_cell[label]:+9.3f}  {label}" for label in ranked)
    raise AssertionError(
        f"{exceeding} of {len(ranked)} cells are above {per_cell} standard errors "
        f"(at most {max_exceedances} allowed); the largest |z| is {largest:.3f} "
        f"(cap {hard_cap}). Every cell, by decreasing |z|:\n{table}"
    )


def simulate_periodic_par1(
    psi: npt.ArrayLike,
    correlation: npt.ArrayLike,
    mean: npt.ArrayLike,
    std: npt.ArrayLike,
    n_traj: int,
    n_occ: int,
    z0: npt.ArrayLike,
    seed: int,
) -> np.ndarray:
    """Trajectories of a periodic PAR(1) process, shape ``(n_traj, n_occ, n_hydro)``.

    ``z_t = ψ_{m(t)} z_{t−1} + √(1 − ψ_{m(t)}²) · L η_t`` with ``L`` the Cholesky
    factor of *correlation*, ``η_t`` standard normal and ``z_{−1} = z0`` in every
    trajectory; the season of occurrence ``t`` is ``t mod cycle_length``. The
    output is ``mean + std · z`` and holds every occurrence, the warm-up
    included. *psi* has shape ``(cycle_length, n_hydro)``; *mean* and *std*
    broadcast to it. Exact for the closure of a PAR(1) model, whose
    ``ρ_m(1) = ψ_m`` makes ``√(1 − ψ_m²)`` the residual std ratio.
    """
    coefficients = np.asarray(psi, dtype=np.float64)
    cycle_length, n_hydro = coefficients.shape
    noise = np.random.default_rng(seed).standard_normal((n_traj, n_occ, n_hydro))
    noise = noise @ np.linalg.cholesky(np.asarray(correlation, dtype=np.float64)).T
    z = np.empty((n_traj, n_occ, n_hydro))
    state = np.broadcast_to(np.asarray(z0, dtype=np.float64), (n_traj, n_hydro))
    for t in range(n_occ):
        phi = coefficients[t % cycle_length]
        state = phi * state + np.sqrt(1 - phi**2) * noise[:, t]
        z[:, t] = state
    season = np.arange(n_occ) % cycle_length
    centre = np.broadcast_to(np.asarray(mean, dtype=np.float64), coefficients.shape)
    scale = np.broadcast_to(np.asarray(std, dtype=np.float64), coefficients.shape)
    return centre[season] + scale[season] * z
