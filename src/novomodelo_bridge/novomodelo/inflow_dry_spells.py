"""Dry spells of the inflow series, censored at the edges of the comparison.

A spell is a maximal run of compared occurrences whose inflow is strictly below
the threshold ``threshold_factor * reference_means[season, entity]``. Its
duration is the number of occurrences, its deficit the sum of ``threshold -
inflow`` over them and its intensity the deficit over the duration.

A ``NaN`` cell is neither dry nor wet: it ends a run and makes the spells beside
it censored, because their real length is unknown. A spell that holds the first
compared occurrence or the last occurrence is censored too. A censored spell is
counted, never averaged, so the two sides lose their edge spells alike.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl

from novomodelo_bridge.novomodelo.inflow_indicators_schema import kernel_frame
from novomodelo_bridge.novomodelo.inflow_scenario_set import (
    InflowScenarioSet,
    normalized_weights,
)

DRY_SPELL_INDICATORS = (
    "dry_spell_frequency",
    "dry_spell_duration_mean",
    "dry_spell_deficit_mean",
    "dry_spell_intensity_mean",
    "dry_spell_censored_fraction",
)
_Row = tuple[float | None, int, str | None]
_UNSAMPLED: tuple[_Row, ...] = ((None, 0, "insufficient_sample"),) * len(
    DRY_SPELL_INDICATORS
)


@dataclasses.dataclass(frozen=True)
class DrySpellSettings:
    """The threshold of a season is ``threshold_factor`` times its long-term mean."""

    threshold_factor: float = 1.0


def dry_spell_rows(
    scenarios: InflowScenarioSet,
    reference_means: np.ndarray,
    settings: DrySpellSettings,
) -> pl.DataFrame:
    """Weighted dry-spell frequency, duration, deficit, intensity and censoring.

    *reference_means* has shape ``(cycle_length, n_entities)``: the long-term
    mean of each season and entity, in the unit of the set. Rows run by entity
    and, within it, by the five indicators in the order below; ``season_id``,
    ``lag`` and ``peer_entity_id`` are null.

    Only the compared occurrences are read, those of each entity from its own
    ``compare_start`` on. A trajectory weighs ``p_c``, its weight renormalised
    over the trajectories with a compared cell present for the entity, and each
    of its spells carries that weight.

    - ``dry_spell_frequency``: complete spells per cycle, ``sum(p_c * n_c)``
      over the entity's ``n_compared / cycle_length``. It is ``0.0`` when no
      spell is complete. ``sample_size`` counts the complete spells.
    - ``dry_spell_duration_mean``, ``dry_spell_deficit_mean`` and
      ``dry_spell_intensity_mean``: the weighted mean over the complete spells
      of the duration, the deficit and the per-spell deficit over duration, not
      the ratio of the two means. Null with ``insufficient_sample`` when no
      complete spell carries weight. ``sample_size`` counts the complete spells.
    - ``dry_spell_censored_fraction``: the weight of the censored spells over
      the weight of all spells, null with ``insufficient_sample`` when there is
      no spell. ``sample_size`` counts every spell.

    An entity with a ``reference_means`` entry that is not finite or not
    positive, or with no weighted compared cell, has its five rows null with
    ``insufficient_sample`` and ``sample_size`` 0.

    Raises:
        ValueError: when *reference_means* does not have the shape above.
    """
    n_entities = len(scenarios.entity_ids)
    expected = (scenarios.cycle_length, n_entities)
    if reference_means.shape != expected:
        raise ValueError(
            f"reference_means must have shape {expected}, got {reference_means.shape}"
        )
    usable = (np.isfinite(reference_means) & (reference_means > 0)).all(axis=0)
    starts = scenarios.compare_start.tolist()
    rows = [
        _entity_rows(
            scenarios.weights,
            scenarios.values[:, starts[e] :, e],
            settings.threshold_factor
            * reference_means[scenarios.season_ids[starts[e] :], e],
            scenarios.cycle_length,
        )
        if usable[e]
        else _UNSAMPLED
        for e in range(n_entities)
    ]
    return kernel_frame(
        {
            "indicator": indicator,
            "entity_id": int(entity_id),
            "value": value,
            "sample_size": sample_size,
            "null_reason": null_reason,
        }
        for e, entity_id in enumerate(scenarios.entity_ids)
        for indicator, (value, sample_size, null_reason) in zip(
            DRY_SPELL_INDICATORS, rows[e]
        )
    )


def sliding_windows(
    scenarios: InflowScenarioSet, length: int, step: int, start_season: int
) -> InflowScenarioSet | None:
    """The historical record cut into equal-weight trajectories of *length* occurrences.

    A window starts at an occurrence of *start_season*, the first one and then
    every *step* occurrences, and ends at or before the last occurrence. The
    occurrences are assumed to cycle through the seasons without a gap, so
    every window has the seasons of the first. Origin and entities are kept and
    every occurrence of a window is compared. ``None`` when no window fits.

    Raises:
        ValueError: when *scenarios* has more than one trajectory or an entity
            whose ``compare_start`` is not 0, or when *length* or *step* is
            below 1.
    """
    if scenarios.values.shape[0] != 1 or (scenarios.compare_start != 0).any():
        raise ValueError(
            "sliding_windows needs one trajectory with compare_start 0, got "
            f"{scenarios.values.shape[0]} and {scenarios.compare_start.tolist()}"
        )
    if length < 1 or step < 1:
        raise ValueError(f"length and step must be at least 1, got {length} and {step}")
    seasons = scenarios.season_ids
    candidates = np.flatnonzero(seasons == start_season)
    starts = candidates[(candidates - candidates[:1]) % step == 0]
    starts = starts[starts + length <= seasons.size]
    if not starts.size:
        return None
    return InflowScenarioSet.build(
        scenarios.origin,
        np.stack([scenarios.values[0, s : s + length] for s in starts]),
        seasons[starts[0] : starts[0] + length],
        scenarios.entity_ids,
        scenarios.cycle_length,
    )


def _entity_rows(
    weights: np.ndarray, cells: np.ndarray, threshold: np.ndarray, cycle_length: int
) -> tuple[_Row, ...]:
    """The five rows of one entity from its ``(trajectory, compared occurrence)`` cells."""
    present = ~np.isnan(cells)
    probabilities = normalized_weights(weights, present.any(axis=1, keepdims=True))[
        :, 0
    ]
    if not probabilities.any():
        return _UNSAMPLED
    trajectory, duration, deficit, censored = _spells(cells, present, threshold)
    weight = probabilities[trajectory]
    complete = ~censored
    n_complete = int(complete.sum())
    complete_weight = weight[complete]
    total_complete = complete_weight.sum()

    def mean_row(per_spell: np.ndarray) -> _Row:
        if total_complete <= 0:
            return None, n_complete, "insufficient_sample"
        return (
            float((complete_weight * per_spell[complete]).sum() / total_complete),
            n_complete,
            None,
        )

    total = weight.sum()
    censored_row: _Row = (
        (None, len(weight), "insufficient_sample")
        if total <= 0
        else (float(weight[censored].sum() / total), len(weight), None)
    )
    cycles = cells.shape[1] / cycle_length
    return (
        (float(total_complete / cycles), n_complete, None),
        mean_row(duration),
        mean_row(deficit),
        mean_row(deficit / duration),
        censored_row,
    )


def _spells(
    cells: np.ndarray, present: np.ndarray, threshold: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trajectory, duration, deficit and censoring of each spell, in cell order.

    *cells* and *present* have shape ``(trajectory, occurrence)`` and
    *threshold* ``(occurrence,)``. A spell never crosses a trajectory.
    """
    below = present & (cells < threshold)
    starts = below.copy()
    starts[:, 1:] &= ~below[:, :-1]
    spell_of_cell = (np.cumsum(starts.ravel()) - 1)[below.ravel()]
    duration = np.bincount(spell_of_cell, minlength=int(starts.sum()))
    deficit = np.bincount(
        spell_of_cell,
        weights=(threshold - cells).ravel()[below.ravel()],
        minlength=duration.size,
    )
    trajectory, first = np.nonzero(starts)
    last = first + duration - 1
    # Padding with True keeps a spell at an edge from also reading as beside a NaN.
    padded = np.pad(present, ((0, 0), (1, 1)), constant_values=True)
    beside_missing = ~(padded[trajectory, first] & padded[trajectory, last + 2])
    censored = (first == 0) | (last == cells.shape[1] - 1) | beside_missing
    return trajectory, duration, deficit, censored
