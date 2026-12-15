"""Tests for :func:`autocorrelation_rows`, the weighted periodic autocorrelation kernel.

A pair is an occurrence of a season from the entity's ``compare_start`` on and
the cell ``lag`` occurrences earlier in the same trajectory, which may be a
context occurrence. Mean and std of each member come from the compared
occurrences of its own season.
``tests.inflow_quality_oracle.periodic_acf_reference`` is the independent loop
implementation the kernel is held to.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from novomodelo_bridge.novomodelo.inflow_indicators import autocorrelation_rows
from novomodelo_bridge.novomodelo.inflow_indicators_schema import KERNEL_SCHEMA
from novomodelo_bridge.novomodelo.inflow_scenario_set import InflowScenarioSet
from tests.inflow_quality_oracle import periodic_acf_reference

SEED = 20261209


def _build(
    values: npt.ArrayLike,
    *,
    cycle_length: int = 12,
    weights: npt.ArrayLike | None = None,
    compare_start: int | npt.ArrayLike = 0,
    season_ids: npt.ArrayLike | None = None,
    entity_ids: npt.ArrayLike | None = None,
) -> InflowScenarioSet:
    cube = np.asarray(values, dtype=np.float64)
    return InflowScenarioSet.build(
        "simulation",
        cube,
        np.arange(cube.shape[1]) % cycle_length if season_ids is None else season_ids,
        np.arange(cube.shape[2]) + 1 if entity_ids is None else entity_ids,
        cycle_length,
        weights,
        compare_start,
    )


def _row(
    frame: pl.DataFrame, *, season_id: int, lag: int, entity_id: int = 1
) -> dict[str, object]:
    rows = frame.filter(
        (pl.col("entity_id") == entity_id)
        & (pl.col("season_id") == season_id)
        & (pl.col("lag") == lag)
    )
    assert rows.height == 1
    return rows.row(0, named=True)


def _reference(
    inflow: InflowScenarioSet, entity: int, max_lag: int
) -> dict[tuple[int, int], tuple[float, int]]:
    return periodic_acf_reference(
        inflow.values[:, :, entity],
        inflow.season_ids,
        inflow.weights,
        inflow.cycle_length,
        max_lag,
        int(inflow.compare_start[entity]),
    )


def _assert_matches_reference(inflow: InflowScenarioSet, max_lag: int) -> set[object]:
    """Every row equals the reference; returns the null reasons seen, ``None`` for a value."""
    rows = {
        (r["entity_id"], r["season_id"], r["lag"]): r
        for r in autocorrelation_rows(inflow, max_lag).iter_rows(named=True)
    }
    assert len(rows) == len(inflow.entity_ids) * inflow.cycle_length * max_lag
    reasons: set[object] = set()
    for entity, entity_id in enumerate(inflow.entity_ids.tolist()):
        for (season, lag), (expected, pairs) in _reference(
            inflow, entity, max_lag
        ).items():
            row = rows[entity_id, season, lag]
            assert row["sample_size"] == pairs
            reasons.add(row["null_reason"])
            if math.isnan(expected):
                assert row["value"] is None
                assert row["null_reason"] is not None
            else:
                assert row["null_reason"] is None
                assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)
    return reasons


def test_ramp_series_pairs_two_occurrences_per_season() -> None:
    values = np.arange(24, dtype=np.float64).reshape(1, 24, 1)
    inflow = _build(values)

    frame = autocorrelation_rows(inflow, 1)

    expected, pairs = _reference(inflow, 0, 1)[1, 1]
    assert pairs == 2
    row = _row(frame, season_id=1, lag=1)
    assert row["sample_size"] == 2
    assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)
    assert row["value"] == pytest.approx(1.0, rel=0, abs=1e-12)
    first = _row(frame, season_id=0, lag=1)
    assert first["sample_size"] == 1
    assert first["value"] is None
    assert first["null_reason"] == "insufficient_sample"


def test_two_weighted_trajectories_match_the_hand_computation() -> None:
    values = np.array([[[1.0], [2.0], [3.0], [5.0]], [[2.0], [1.0], [4.0], [2.0]]])
    inflow = _build(values, cycle_length=2, weights=[0.25, 0.75])

    row = _row(autocorrelation_rows(inflow, 1), season_id=1, lag=1)

    assert row["sample_size"] == 4
    assert row["value"] == pytest.approx(
        0.375 / math.sqrt(1.5 * 1.1875), rel=0, abs=1e-12
    )


def test_kernel_matches_the_reference_on_random_sets() -> None:
    rng = np.random.default_rng(SEED)
    reasons: set[object] = set()
    for _ in range(100):
        n_trajectories = int(rng.integers(1, 41))
        n_occurrences = int(rng.integers(24, 61))
        values = rng.normal(100.0, 40.0, size=(n_trajectories, n_occurrences, 2))
        values[rng.random(values.shape) < rng.choice([0.0, 0.15, 0.4])] = np.nan
        inflow = _build(
            values,
            weights=rng.uniform(0.05, 1.0, size=n_trajectories),
            compare_start=int(rng.integers(0, 25)),
        )
        reasons |= _assert_matches_reference(inflow, 12)
    assert reasons == {None, "zero_variance", "insufficient_sample"}


def test_lag_beyond_the_cycle_wraps_the_partner_season() -> None:
    rng = np.random.default_rng(SEED)
    values = rng.normal(100.0, 40.0, size=(5, 30, 2))
    inflow = _build(values, cycle_length=4, compare_start=6)

    reasons = _assert_matches_reference(inflow, 9)

    assert None in reasons


def test_lag_beyond_the_series_or_a_compare_start_at_the_end_has_no_pairs() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(4, 5, 1))

    inflow = _build(values)
    _assert_matches_reference(inflow, 7)
    frame = autocorrelation_rows(inflow, 7)
    for lag in (5, 6, 7):
        row = _row(frame, season_id=2, lag=lag)
        assert row["sample_size"] == 0
        assert row["null_reason"] == "insufficient_sample"
    ended = _build(values, compare_start=5)
    assert _assert_matches_reference(ended, 3) == {"insufficient_sample"}


def test_constant_season_is_zero_variance_as_either_member() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(3, 24, 2))
    values[:, 3::12, 0] = 5.0
    inflow = _build(values)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = autocorrelation_rows(inflow, 4)

    for lag in range(1, 5):
        constant = {3, (3 + lag) % 12}
        for season in range(12):
            row = _row(frame, season_id=season, lag=lag)
            if season in constant:
                assert row["value"] is None
                assert row["null_reason"] == "zero_variance"
            else:
                assert row["null_reason"] is None
                assert row["value"] is not None
            assert (
                _row(frame, season_id=season, lag=lag, entity_id=2)["value"] is not None
            )


def test_zero_variance_outranks_a_sample_of_fewer_than_two_pairs() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(1, 24, 1))
    values[:, 3::12, 0] = 5.0

    frame = autocorrelation_rows(_build(values), 11)

    own = _row(frame, season_id=3, lag=4)
    assert own["sample_size"] == 1
    assert own["null_reason"] == "zero_variance"
    partner = _row(frame, season_id=2, lag=11)
    assert partner["sample_size"] == 1
    assert partner["null_reason"] == "zero_variance"


def test_first_compared_season_pairs_with_its_context_partner() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(3, 24, 1))
    inflow = _build(values, compare_start=12)

    row = _row(autocorrelation_rows(inflow, 1), season_id=0, lag=1)

    expected, pairs = _reference(inflow, 0, 1)[0, 1]
    assert pairs == 3
    assert not math.isnan(expected)
    assert row["sample_size"] == 3
    assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)

    trimmed = _build(values[:, 12:, :], compare_start=0)
    cut_row = _row(autocorrelation_rows(trimmed, 1), season_id=0, lag=1)
    assert cut_row["sample_size"] == 0
    assert cut_row["value"] is None
    assert cut_row["null_reason"] == "insufficient_sample"


def test_rows_run_by_entity_then_season_then_lag() -> None:
    values = np.random.default_rng(SEED).normal(100.0, 40.0, size=(6, 36, 3))
    inflow = _build(values, entity_ids=[10, 20, 30], compare_start=4)

    frame = autocorrelation_rows(inflow, 3)

    assert frame.schema == KERNEL_SCHEMA
    assert frame.select("indicator", "entity_id", "season_id", "lag").rows() == [
        ("autocorrelation", entity_id, season, lag)
        for entity_id in (10, 20, 30)
        for season in range(12)
        for lag in (1, 2, 3)
    ]
    assert frame["peer_entity_id"].null_count() == frame.height


@pytest.mark.parametrize("max_lag", [0, -3])
def test_max_lag_below_one_has_no_rows(max_lag: int) -> None:
    inflow = _build(np.ones((2, 24, 1)))

    frame = autocorrelation_rows(inflow, max_lag)

    assert frame.height == 0
    assert frame.schema == KERNEL_SCHEMA


def _monthly_set(compare_start: npt.ArrayLike, seed: int) -> InflowScenarioSet:
    n_entities = len(np.atleast_1d(compare_start))
    values = np.random.default_rng(seed).normal(100.0, 40.0, size=(5, 36, n_entities))
    return _build(
        values,
        weights=[0.25, 0.25, 0.125, 0.125, 0.25],
        compare_start=compare_start,
    )


def test_a_lag_partner_may_precede_the_entity_start() -> None:
    inflow = _monthly_set([0, 12], SEED)

    row = _row(autocorrelation_rows(inflow, 1), season_id=0, lag=1, entity_id=2)

    expected, pairs = _reference(inflow, 1, 1)[0, 1]
    assert pairs == 10
    assert row["sample_size"] == 10
    assert row["value"] == pytest.approx(expected, rel=0, abs=1e-12)


def test_rows_follow_each_entity_when_the_starts_interleave() -> None:
    rng = np.random.default_rng(SEED)
    reasons: set[object] = set()
    for _ in range(30):
        n_trajectories = int(rng.integers(1, 21))
        n_occurrences = int(rng.integers(24, 49))
        values = rng.normal(100.0, 40.0, size=(n_trajectories, n_occurrences, 4))
        values[rng.random(values.shape) < rng.choice([0.0, 0.2])] = np.nan
        inflow = _build(
            values,
            weights=rng.uniform(0.05, 1.0, size=n_trajectories),
            compare_start=rng.integers(0, n_occurrences + 1, size=4),
        )
        reasons |= _assert_matches_reference(inflow, 12)
    assert None in reasons


def test_an_entity_without_compared_occurrences_is_an_insufficient_sample() -> None:
    inflow = _monthly_set([0, 36], SEED)

    frame = autocorrelation_rows(inflow, 3)

    empty = frame.filter(pl.col("entity_id") == 2)
    assert empty.height == 12 * 3
    assert empty["value"].null_count() == empty.height
    assert empty["null_reason"].unique().to_list() == ["insufficient_sample"]
    assert empty["sample_size"].unique().to_list() == [0]
    assert frame.filter(pl.col("entity_id") == 1).equals(
        autocorrelation_rows(inflow.select_entities([1]), 3)
    )
